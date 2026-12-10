# CVAE training (v7.1) with rotation-focused curriculum, squared geodesic late phase,
# residual FKNet surrogate, multi-sample best-of-K training, early noise warmdown,
# and EMA decoder (true EMA; baked into checkpoints).
#
# Pose layout: [L_pos(0:3), L_quat(3:7), R_pos(7:10), R_quat(10:14)]
# Quaternions are unit and never scaled; positions use pos_scaler.
# Conditioning = [pos_scaled(6), quat_unit(8)]

import os, json, random, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import joblib
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import StepLR
from torch.optim.swa_utils import AveragedModel
from roboticstoolbox import ERobot

# =================== Paths (v7) ===================
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, 'processed')

ckpt_root = os.path.join(base_dir, 'checkpoints')
os.makedirs(ckpt_root, exist_ok=True)
model_path_best = os.path.join(ckpt_root, 'trained_cvae_7_best.pth')
model_path_last = os.path.join(ckpt_root, 'trained_cvae_7_last.pth')
fknet_path_best = os.path.join(ckpt_root, 'trained_fknet_7_best.pth')
fknet_path_last = os.path.join(ckpt_root, 'trained_fknet_7_last.pth')

config_path = os.path.join(ckpt_root, 'best_config_7.json')
urdf_path   = os.path.join(base_dir, 'dualarm_hands.urdf')

# Scalers
x_scaler_path   = os.path.join(data_dir, 'x_scaler_fixed.pkl')
y_scaler_path   = os.path.join(data_dir, 'y_scaler.pkl')
pos_scaler_path = os.path.join(data_dir, 'pos_scaler.pkl')

# =================== Repro ===================
def set_seed(s=1337):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(1337)

# =================== Device ===================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =================== Index helpers ===================
# Pose layout: [L_pos(0:3), L_quat(3:7), R_pos(7:10), R_quat(10:14)]
POS_IDX  = np.r_[0:3, 7:10]     # 6 dims
QUAT_IDX = np.r_[3:7, 10:14]    # 8 dims

def split_pos_quat(pose):
    return pose[..., POS_IDX], pose[..., QUAT_IDX]

def stack_pos_quat(pos6, quat8):
    out = np.empty(pos6.shape[:-1] + (14,), dtype=pos6.dtype)
    out[..., 0:3]   = pos6[..., 0:3]
    out[..., 3:7]   = quat8[..., 0:4]
    out[..., 7:10]  = pos6[..., 3:6]
    out[..., 10:14] = quat8[..., 4:8]
    return out

def normalize_quats_np(q8, eps=1e-8):
    q = q8.copy()
    for s in (slice(0,4), slice(4,8)):
        n = np.linalg.norm(q[..., s], axis=-1, keepdims=True)
        q[..., s] = q[..., s] / np.maximum(n, eps)
        # canonicalize antipodal (w >= 0) for stability
        sign = np.sign(q[..., s.stop-1:s.stop])
        sign[sign==0] = 1.0
        q[..., s] *= np.where(sign < 0, -1.0, 1.0)
    return q

def normalize_quats_torch(q8, eps=1e-8):
    L = q8[:, 0:4]; R = q8[:, 4:8]
    L = L / L.norm(dim=1, keepdim=True).clamp_min(eps)
    R = R / R.norm(dim=1, keepdim=True).clamp_min(eps)
    # canonicalize antipodal (w >= 0)
    L = torch.where(L[:,3:4] < 0, -L, L)
    R = torch.where(R[:,3:4] < 0, -R, R)
    return torch.cat([L, R], dim=1)

# =================== Quaternion algebra ===================
def qmul_np(q1, q2):
    x1,y1,z1,w1 = np.split(q1, 4, axis=-1)
    x2,y2,z2,w2 = np.split(q2, 4, axis=-1)
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    return np.concatenate([x,y,z,w], axis=-1)

def qinv_np(q):
    qi = q.copy(); qi[..., :3] *= -1; return qi

def geodesic_rad_multi(qp8, qt8, eps=1e-8):
    """Average geodesic (radians) over L/R, sign-invariant."""
    B = qp8.shape[0]
    qp = qp8.contiguous().view(B*2, 4); qt = qt8.contiguous().view(B*2, 4)
    qp = qp / qp.norm(dim=-1, keepdim=True).clamp_min(eps)
    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (qp * qt).sum(-1).abs().clamp(min=0.0, max=1.0 - 1e-7)
    return (2.0 * torch.arccos(dot)).view(B,2).mean()

def geodesic_rad_sq_multi(qp8, qt8, eps=1e-8):
    """Squared geodesic (radians^2) averaged over L/R; sharper near 0."""
    B = qp8.shape[0]
    qp = qp8.contiguous().view(B*2, 4); qt = qt8.contiguous().view(B*2, 4)
    qp = qp / qp.norm(dim=-1, keepdim=True).clamp_min(eps)
    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (qp * qt).sum(-1).abs().clamp(min=0.0, max=1.0 - 1e-7)
    ang = 2.0 * torch.arccos(dot)
    return (ang*ang).view(B,2).mean()

@torch.no_grad()
def qangle_deg_torch(qp8, qt8, eps=1e-8):
    B = qp8.shape[0]
    qp = qp8.contiguous().view(B*2, 4); qt = qt8.contiguous().view(B*2, 4)
    qp = qp / qp.norm(dim=-1, keepdim=True).clamp_min(eps)
    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (qp * qt).sum(-1).abs().clamp(min=0.0, max=1.0)
    return (2.0 * torch.arccos(dot) * (180.0/np.pi)).mean()

# =================== Load Data ===================
X_train_scaled = np.load(os.path.join(data_dir, 'X_train_scaled_fixed.npy'))
X_val_scaled   = np.load(os.path.join(data_dir, 'X_val_scaled_fixed.npy'))
y_train_scaled = np.load(os.path.join(data_dir, 'y_train_scaled.npy'))
y_val_scaled   = np.load(os.path.join(data_dir, 'y_val_scaled.npy'))

x_scaler = joblib.load(x_scaler_path)
y_scaler = joblib.load(y_scaler_path)

# Recover REAL poses
X_train_real = x_scaler.inverse_transform(X_train_scaled)
X_val_real   = x_scaler.inverse_transform(X_val_scaled)

# Split and normalize dataset quats (real, canonicalized)
pos_train_real, quat_train_real = split_pos_quat(X_train_real)
pos_val_real,   quat_val_real   = split_pos_quat(X_val_real)
quat_train_real = normalize_quats_np(quat_train_real)
quat_val_real   = normalize_quats_np(quat_val_real)

# Position-only scaler
if os.path.exists(pos_scaler_path):
    pos_scaler = joblib.load(pos_scaler_path)
else:
    from sklearn.preprocessing import StandardScaler
    pos_scaler = StandardScaler().fit(pos_train_real)
    os.makedirs(os.path.dirname(pos_scaler_path), exist_ok=True)
    joblib.dump(pos_scaler, pos_scaler_path)

pos_train_scaled = pos_scaler.transform(pos_train_real)
pos_val_scaled   = pos_scaler.transform(pos_val_real)

# Conditioning tensors: [pos_scaled(6), quat_unit(8)]
X_train_cond = stack_pos_quat(pos_train_scaled, quat_train_real)
X_val_cond   = stack_pos_quat(pos_val_scaled,   quat_val_real)

# Torch tensors
X_train = torch.tensor(X_train_cond, dtype=torch.float32)
X_val   = torch.tensor(X_val_cond,   dtype=torch.float32)
y_train = torch.tensor(y_train_scaled, dtype=torch.float32)
y_val   = torch.tensor(y_val_scaled,   dtype=torch.float32)

BATCH_SIZE = 256
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE,
                          shuffle=True, drop_last=False, pin_memory=True)
val_loader   = DataLoader(TensorDataset(X_val,   y_val),   batch_size=BATCH_SIZE,
                          shuffle=False, drop_last=False, pin_memory=True)

# =================== URDF helpers ===================
def matrix_to_quaternion(T):
    R = T[:3, :3]
    q = np.empty(4)
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q[3] = 0.25 / s
        q[0] = (R[2, 1] - R[1, 2]) * s
        q[1] = (R[0, 2] - R[2, 0]) * s
        q[2] = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0*np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            q[3] = (R[2,1]-R[1,2])/s; q[0] = 0.25*s
            q[1] = (R[0,1]+R[1,0])/s; q[2] = (R[0,2]+R[2,0])/s
        elif R[1,1] > R[2,2]:
            s = 2.0*np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            q[3] = (R[0,2]-R[2,0])/s; q[0] = (R[0,1]+R[1,0])/s
            q[1] = 0.25*s; q[2] = (R[1,2]+R[2,1])/s
        else:
            s = 2.0*np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            q[3] = (R[1,0]-R[0,1])/s; q[0] = (R[0,2]+R[2,0])/s
            q[1] = (R[1,2]+R[2,1])/s; q[2] = 0.25*s
    q /= np.linalg.norm(q)
    return q  # xyzw

def urdf_pose_real(robot, q_real, left_link, right_link):
    robot.q = q_real
    LT = robot.fkine(robot.q, end=left_link.name).A
    RT = robot.fkine(robot.q, end=right_link.name).A
    left_pose  = np.concatenate([LT[:3,3], matrix_to_quaternion(LT)])
    right_pose = np.concatenate([RT[:3,3], matrix_to_quaternion(RT)])
    return np.concatenate([left_pose, right_pose])  # (14,)

# =================== Models ===================
class CVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.latent_dim = cfg['latent_dim']
        H = cfg['hidden_dim']
        pose_dim  = cfg['pose_dim']
        joint_dim = cfg['joint_dim']
        self.prior_tanh = bool(cfg.get('prior_tanh', False))

        self.prior_net = nn.Sequential(
            nn.Linear(pose_dim, H//2), nn.ReLU(), nn.Linear(H//2, self.latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + pose_dim, H),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, joint_dim)
        )
        # encoder is unused but kept for compatibility
        self.encoder = nn.Sequential(
            nn.Linear(pose_dim + joint_dim, H),
            nn.ReLU(), nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, self.latent_dim)
        )
        def xavier_(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        self.apply(xavier_)

    def prior_mu(self, pose):
        mu = self.prior_net(pose)
        return torch.tanh(mu) if self.prior_tanh else mu
    def decode(self, z, pose):
        return self.decoder(torch.cat([z, pose], dim=1))
    def encode_mu(self, pose, joint):
        return self.encoder(torch.cat([pose, joint], dim=1))

class FKNet(nn.Module):
    """Residual MLP + LayerNorm; better angle surrogate."""
    def __init__(self, joint_dim=14, hidden=1024):
        super().__init__()
        self.inp = nn.Linear(joint_dim, hidden)
        self.b1 = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden))
        self.b3 = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden))
        self.ln = nn.LayerNorm(hidden)
        self.head_pos  = nn.Linear(hidden, 6)
        self.head_quat = nn.Linear(hidden, 8)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, q_scaled):
        h = self.inp(q_scaled)
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        h = self.ln(h)
        pos = self.head_pos(h)
        qr  = self.head_quat(h)
        L = qr[:,0:4]; R = qr[:,4:8]
        L = L / L.norm(dim=1, keepdim=True).clamp_min(1e-8)
        R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-8)
        # canonicalize
        L = torch.where(L[:,3:4] < 0, -L, L)
        R = torch.where(R[:,3:4] < 0, -R, R)
        return pos, torch.cat([L,R], dim=1)

# =================== Validation ===================
def validation_step_decoder_only(model, decoder_mod, val_loader, robot, left_link, right_link, y_scaler, qoff_L, qoff_R):
    """Use provided decoder module (EMA or live)."""
    model.eval()
    val_joint_mse = 0.0
    total_pos_err_m, total_rot_deg = 0.0, 0.0
    n_batches = 0
    with torch.no_grad():
        for pose_cond, joint in val_loader:
            pose_cond = pose_cond.to(device, non_blocking=True)
            joint     = joint.to(device, non_blocking=True)
            mu_p = model.prior_mu(pose_cond)
            y_pred_scaled = decoder_mod(torch.cat([mu_p, pose_cond], dim=1))

            val_joint_mse += F.mse_loss(y_pred_scaled, joint, reduction='mean').item()
            n_batches += 1

            jp_real = y_scaler.inverse_transform(y_pred_scaled.detach().cpu().numpy())
            jt_real = y_scaler.inverse_transform(joint.detach().cpu().numpy())

            pos_err_sum, rot_deg_sum = 0.0, 0.0
            for i in range(pose_cond.size(0)):
                pred_pose_real = urdf_pose_real(robot, jp_real[i], left_link, right_link)
                true_pose_real = urdf_pose_real(robot, jt_real[i], left_link, right_link)

                pos_L_err = np.linalg.norm(pred_pose_real[0:3]-true_pose_real[0:3])
                pos_R_err = np.linalg.norm(pred_pose_real[7:10]-true_pose_real[7:10])
                pos_err_sum += 0.5*(pos_L_err+pos_R_err)

                # quats (apply constant offsets)
                qL_pred = pred_pose_real[3:7]; qR_pred = pred_pose_real[10:14]
                qL_true = true_pose_real[3:7]; qR_true = true_pose_real[10:14]

                qL_pred_al = qmul_np(qoff_L, qL_pred[None,:])[0]
                qR_pred_al = qmul_np(qoff_R, qR_pred[None,:])[0]

                q_pred8 = torch.tensor(np.r_[qL_pred_al, qR_pred_al], dtype=torch.float32, device=device).unsqueeze(0)
                q_true8 = torch.tensor(np.r_[qL_true, qR_true], dtype=torch.float32, device=device).unsqueeze(0)
                rot_deg_sum += qangle_deg_torch(q_pred8, q_true8).item()

            total_pos_err_m += pos_err_sum/pose_cond.size(0)
            total_rot_deg   += rot_deg_sum/pose_cond.size(0)

    return (val_joint_mse/max(1,n_batches),
            total_pos_err_m/max(1,n_batches),
            total_rot_deg/max(1,n_batches))

# =================== Calibration (GT-based) ===================
def estimate_quat_offsets(robot, y_scaled, x_real_quats, left_link, right_link, y_scaler, max_samples=20000):
    """
    Estimate constant per-wrist quaternion offsets to align URDF FK quats to dataset quats.
    delta = q_data ⊗ inv(q_urdf_true). Returns qoff_L, qoff_R (xyzw).
    """
    N = min(len(y_scaled), max_samples)
    idx = np.random.permutation(len(y_scaled))[:N]
    q_real = y_scaler.inverse_transform(y_scaled[idx])

    deltas_L, deltas_R = [], []
    for i in range(N):
        pose_urdf = urdf_pose_real(robot, q_real[i], left_link, right_link)
        qL_u, qR_u = pose_urdf[3:7], pose_urdf[10:14]
        qL_d, qR_d = x_real_quats[idx[i], 0:4], x_real_quats[idx[i], 4:8]
        dL = qmul_np(qL_d[None,:], qinv_np(qL_u[None,:]))[0]
        dR = qmul_np(qR_d[None,:], qinv_np(qR_u[None,:]))[0]
        dL *= np.sign(dL[3]); dR *= np.sign(dR[3])
        deltas_L.append(dL); deltas_R.append(dR)

    qoff_L = normalize_quats_np(np.mean(np.stack(deltas_L), axis=0))
    qoff_R = normalize_quats_np(np.mean(np.stack(deltas_R), axis=0))
    return qoff_L, qoff_R

# =================== EMA helpers ===================
def ema_avg_fn(ema_param, current_param, num_averaged):
    beta = 0.99
    return ema_param * beta + current_param * (1.0 - beta)

def _bake_ema_into_decoder(model, ema_decoder):
    """Copy EMA weights into live decoder for saving/eval."""
    if ema_decoder is None:
        return
    model.decoder.load_state_dict(ema_decoder.module.state_dict())

# =================== Training ===================
def main():
    cfg = {
        'joint_dim': 14, 'pose_dim': 14, 'latent_dim': 96, 'hidden_dim': 1024,
        'learning_rate': 1e-3,
        # Rebalanced: protect position, keep rotation strong (stronger than v6)
        'w_joint': 2.0, 'w_pos': 36.0, 'w_rot': 4.0,
        'w_pos_urdf': 32.0, 'w_rot_urdf': 16.0,
        # Early & stronger bump on surrogate rotation
        'rot_surrogate_bump_final': 3.0,
        'rot_bump_start_frac': 0.33,
        # Regularization + noise (with earlier warmdown)
        'lambda_mu_l2': 1e-3, 'mu_noise': 0.03,
        # Stronger FKNet schedule
        'fk_pretrain_epochs': 35, 'fk_consistency_epochs': 6,
        # Main epochs + clip
        'epochs': 80, 'grad_clip': 1.0,
        # Prior activation (must match eval)
        'prior_tanh': False,
        # Orientation-only fine-tune
        'ori_finetune_epochs': 20, 'ori_finetune_lr': 7.5e-4,
        # Curriculum / variants
        'sq_geod_switch_epoch': 20,        # use squared geodesic after this epoch
        'multisample_start_epoch': 5,      # start best-of-K training
        'multisample_K': 8,
        'multisample_sigma': 0.12,
        # EMA of decoder
        'use_decoder_ema': True,
    }
    os.makedirs(os.path.dirname(model_path_best), exist_ok=True)
    with open(config_path, 'w') as f: json.dump(cfg, f, indent=4)
    print(f"✅ Saved config to {config_path}")

    # Robot
    robot = ERobot.URDF(urdf_path)
    left_link  = robot.link_dict['left_lbr_iiwa_link_7']
    right_link = robot.link_dict['right_lbr_iiwa_link_7']

    # Dataset↔URDF sanity (positions)
    with torch.no_grad():
        idx = np.random.permutation(len(y_train_scaled))[: min(2048, len(y_train_scaled))]
        q_real_subset = y_scaler.inverse_transform(y_train_scaled[idx])
        x_real_subset = x_scaler.inverse_transform(X_train_scaled[idx])
        pos_errs = []
        for i in range(len(idx)):
            pose_real_urdf = urdf_pose_real(robot, q_real_subset[i], left_link, right_link)
            pos_L_err = np.linalg.norm(pose_real_urdf[:3]   - x_real_subset[i][:3])
            pos_R_err = np.linalg.norm(pose_real_urdf[7:10] - x_real_subset[i][7:10])
            pos_errs.append(0.5*(pos_L_err+pos_R_err))
        mean_sanity = float(np.mean(pos_errs))
        print(f"🔎 Dataset↔URDF sanity: avg pos error = {mean_sanity:.4f} m")

    # ---------- Quaternion calibration (GT-based) ----------
    quat_train_data = normalize_quats_np(quat_train_real)  # (N,8)
    qoff_L, qoff_R = estimate_quat_offsets(
        robot, y_train_scaled, quat_train_data, left_link, right_link, y_scaler, max_samples=20000
    )
    # Quick sanity
    idx_chk = np.random.permutation(len(y_train_scaled))[:4096]
    jt_real_chk = y_scaler.inverse_transform(y_train_scaled[idx_chk])
    data_q_chk  = quat_train_data[idx_chk]
    urdf_q_chk = []
    urdf_q_chk_al = []
    for i in range(len(idx_chk)):
        p = urdf_pose_real(robot, jt_real_chk[i], left_link, right_link)
        qL, qR = p[3:7], p[10:14]
        urdf_q_chk.append(np.r_[qL, qR])
        qL_al = qmul_np(qoff_L[None,:], qL[None,:])[0]
        qR_al = qmul_np(qoff_R[None,:], qR[None,:])[0]
        urdf_q_chk_al.append(np.r_[qL_al, qR_al])
    urdf_q_chk = torch.tensor(np.stack(urdf_q_chk), dtype=torch.float32, device=device)
    urdf_q_chk_al = torch.tensor(np.stack(urdf_q_chk_al), dtype=torch.float32, device=device)
    data_q_chk_t  = torch.tensor(data_q_chk, dtype=torch.float32, device=device)
    ang_before = qangle_deg_torch(urdf_q_chk, data_q_chk_t).item()
    ang_after  = qangle_deg_torch(urdf_q_chk_al, data_q_chk_t).item()
    print(f"🧭 Quat sanity (URDF→dataset): before={ang_before:.2f}° | after={ang_after:.2f}°")

    # ---- Build models ----
    model = CVAE(cfg).to(device)
    fknet = FKNet(joint_dim=cfg['joint_dim'], hidden=1024).to(device)

    # ---- FKNet pretrain (residual; rot emphasized) ----
    opt_fk = torch.optim.Adam(fknet.parameters(), lr=2.5e-3, weight_decay=1e-5)
    best_fk = float('inf'); best_fk_state = None

    for ep in range(cfg['fk_pretrain_epochs']):
        fknet.train(); total = 0.0
        for Xb_cpu, Yb_cpu in train_loader:
            Xb = Xb_cpu.to(device, non_blocking=True)  # [pos_scaled, quat_unit]
            Yb = Yb_cpu.to(device, non_blocking=True)  # joints_scaled

            # mild noise helps
            Yb_noisy = Yb + 0.01 * torch.randn_like(Yb)

            pos_gt  = Xb[:, POS_IDX]
            quat_gt = torch.cat([Xb[:,3:7], Xb[:,10:14]], dim=1)
            pos_pred, quat_pred = fknet(Yb_noisy)

            pos_loss_fk = F.mse_loss(pos_pred, pos_gt)
            rot_loss_fk = geodesic_rad_multi(quat_pred, quat_gt)
            # emphasize rotation more
            loss = 1.2 * pos_loss_fk + 1.8 * rot_loss_fk

            opt_fk.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fknet.parameters(), 1.0)
            opt_fk.step()
            total += loss.item()

        avg = total/max(1,len(train_loader))
        print(f"[FKNet pretrain] ep {ep+1:02d}/{cfg['fk_pretrain_epochs']} loss={avg:.4f}")
        if np.isfinite(avg) and avg < best_fk:
            best_fk = avg
            best_fk_state = {k: v.detach().cpu().clone() for k, v in fknet.state_dict().items()}
            torch.save({'state_dict': fknet.state_dict()}, fknet_path_best)

    # ---- FKNet URDF-consistency (aligned quats) ----
    for g in opt_fk.param_groups: g['lr'] = 1.5e-3
    for ep in range(cfg['fk_consistency_epochs']):
        fknet.train(); total = 0.0
        for Xb_cpu, Yb_cpu in train_loader:
            Xb = Xb_cpu.to(device, non_blocking=True)
            Yb = Yb_cpu.to(device, non_blocking=True)

            pos_pred, quat_pred = fknet(Yb)
            pos_gt  = Xb[:, POS_IDX]
            quat_gt = torch.cat([Xb[:,3:7], Xb[:,10:14]], dim=1)

            # URDF FK (GT joints) with alignment
            Yb_np_real = y_scaler.inverse_transform(Yb.detach().cpu().numpy())
            urdf_pos_real = np.empty((Yb_np_real.shape[0], 6), dtype=np.float32)
            urdf_quat_al  = np.empty((Yb_np_real.shape[0], 8), dtype=np.float32)
            for i in range(Yb_np_real.shape[0]):
                p = urdf_pose_real(robot, Yb_np_real[i], left_link, right_link)
                urdf_pos_real[i] = np.r_[p[0:3], p[7:10]]
                qL_al = qmul_np(qoff_L[None,:], p[3:7][None,:])[0]
                qR_al = qmul_np(qoff_R[None,:], p[10:14][None,:])[0]
                urdf_quat_al[i] = np.r_[qL_al, qR_al]
            urdf_pos_scaled = pos_scaler.transform(urdf_pos_real)
            urdf_quat_al_t  = torch.from_numpy(urdf_quat_al).to(device)
            urdf_pos_scaled_t = torch.from_numpy(urdf_pos_scaled).to(device)

            loss_gt   = F.mse_loss(pos_pred, pos_gt) + geodesic_rad_multi(quat_pred, quat_gt)
            loss_urdf = F.mse_loss(pos_pred, urdf_pos_scaled_t) + geodesic_rad_multi(quat_pred, urdf_quat_al_t)
            loss = 0.5*loss_gt + 0.5*loss_urdf

            opt_fk.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fknet.parameters(), 1.0)
            opt_fk.step()
            total += loss.item()
        print(f"[FKNet URDF-consistency] ep {ep+1:02d}/{cfg['fk_consistency_epochs']} loss={total/max(1,len(train_loader)):.4f}")

    # Restore best FKNet
    if best_fk_state is not None:
        fknet.load_state_dict(best_fk_state)
    torch.save({'state_dict': fknet.state_dict()}, fknet_path_last)
    torch.save({'state_dict': fknet.state_dict()}, fknet_path_best)
    print(f"✅ FKNet saved to {fknet_path_last} and {fknet_path_best}")

    # Freeze FKNet
    fknet.eval()
    for p in fknet.parameters(): p.requires_grad = False

    # ---- CVAE training ----
    optimizer = torch.optim.Adam([
        {'params': model.prior_net.parameters(), 'lr': cfg['learning_rate']},
        {'params': model.decoder.parameters(),   'lr': cfg['learning_rate']},
    ])
    # slightly slower decay helps long-tail convergence
    scheduler = StepLR(optimizer, step_size=12, gamma=0.92)

    # EMA for decoder (true EMA)
    ema_decoder = AveragedModel(model.decoder, avg_fn=ema_avg_fn) if cfg['use_decoder_ema'] else None

    best_val = {'rot_deg': float('inf'), 'pos_m': float('inf')}
    mu_noise0 = cfg['mu_noise']
    bump_start = int(cfg['rot_bump_start_frac'] * cfg['epochs'])
    sq_switch  = int(cfg['sq_geod_switch_epoch'])
    ms_start   = int(cfg['multisample_start_epoch'])

    for epoch in range(cfg['epochs']):
        model.train()

        # Late bump on surrogate rotation (earlier + stronger)
        if epoch <= bump_start:
            rot_bump = 1.0
        else:
            frac = (epoch - bump_start) / max(1, cfg['epochs'] - bump_start)
            rot_bump = 1.0 + (cfg['rot_surrogate_bump_final'] - 1.0) * min(max(frac, 0.0), 1.0)

        # choose rotation loss form
        rot_loss_fn = geodesic_rad_multi if epoch < sq_switch else geodesic_rad_sq_multi

        totals = {'loss':0.0,'jmse':0.0,'pmse':0.0,'rgeod':0.0,'purdf':0.0,'rurdf':0.0,'mul2':0.0,'jreg':0.0}
        for pose_cpu, joint_cpu in train_loader:
            pose  = pose_cpu.to(device, non_blocking=True)   # [pos_scaled, quat_unit]
            joint = joint_cpu.to(device, non_blocking=True)  # joints_scaled

            mu_p = model.prior_mu(pose)
            # Noise warmdown: disable at bump start
            if epoch < bump_start and mu_noise0 > 0:
                mu_p = mu_p + mu_noise0 * torch.randn_like(mu_p)

            # base decode
            y_hat = model.decode(mu_p, pose)

            # multi-sample best-of-K (bridge to test-time) after a few epochs
            if epoch >= ms_start and cfg['multisample_K'] > 1:
                K = cfg['multisample_K']
                zs = mu_p.unsqueeze(1) + cfg['multisample_sigma']*torch.randn(pose.size(0), K, mu_p.size(1), device=pose.device)
                pose_rep = pose.unsqueeze(1).expand(-1, K, -1)
                y_cands = model.decoder(torch.cat([zs, pose_rep], dim=-1))  # (B,K,joint_dim)

                # score each candidate via surrogate (rot + small pos term)
                B,K,_ = y_cands.shape
                y_flat = y_cands.contiguous().view(B*K, -1)
                pos_predK, quat_predK = fknet(y_flat)
                pos_gtK  = pose[:, POS_IDX].unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)
                quat_gtK = torch.cat([pose[:,3:7], pose[:,10:14]], dim=1).unsqueeze(1).expand(-1, K, -1).reshape(B*K, -1)

                def geod_per(qp8, qt8, squared=False):
                    Bk = qp8.shape[0]
                    qp = qp8.contiguous().view(Bk*2,4); qt = qt8.contiguous().view(Bk*2,4)
                    qp = qp / qp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    dot = (qp * qt).sum(-1).abs().clamp(min=0.0, max=1.0 - 1e-7)
                    ang = 2.0*torch.arccos(dot)
                    val = (ang*ang if squared else ang).view(B, K, 2).mean(-1)
                    return val

                rotK = geod_per(quat_predK, quat_gtK, squared=(epoch >= sq_switch))
                posK = ((pos_predK - pos_gtK)**2).mean(dim=1).view(B,K)
                score = rotK + 0.25*posK.sqrt()  # small pos weight
                best_idx = torch.argmin(score, dim=1)
                y_hat = y_cands[torch.arange(B, device=pose.device), best_idx]

            pos_pred_scaled, quat_pred = fknet(y_hat)
            pos_gt_scaled = pose[:, POS_IDX]
            quat_gt = torch.cat([pose[:,3:7], pose[:,10:14]], dim=1)

            joint_loss = F.mse_loss(y_hat, joint)
            pos_loss   = F.mse_loss(pos_pred_scaled, pos_gt_scaled)
            rot_loss   = rot_loss_fn(quat_pred, quat_gt)  # surrogate rot
            mu_p_l2    = mu_p.pow(2).mean()

            # Real-URDF pos/rot (with alignment) -- non-diff
            with torch.no_grad():
                y_hat_real = y_scaler.inverse_transform(y_hat.detach().cpu().numpy())
                pos_gt_real_np = pos_scaler.inverse_transform(pos_gt_scaled.detach().cpu().numpy())

            fk_pos_pred_np = np.empty((y_hat_real.shape[0], 6), dtype=np.float32)
            fk_quat_pred_np = np.empty((y_hat_real.shape[0], 8), dtype=np.float32)
            for i in range(y_hat_real.shape[0]):
                p = urdf_pose_real(robot, y_hat_real[i], left_link, right_link)
                fk_pos_pred_np[i] = np.r_[p[0:3], p[7:10]]
                qL_al = qmul_np(qoff_L[None,:], p[3:7][None,:])[0]
                qR_al = qmul_np(qoff_R[None,:], p[10:14][None,:])[0]
                fk_quat_pred_np[i] = np.r_[qL_al, qR_al]

            fk_pos_pred = torch.from_numpy(fk_pos_pred_np).to(device)
            fk_quat_pred_al = normalize_quats_torch(torch.from_numpy(fk_quat_pred_np).to(device))

            gt_pos_real = torch.from_numpy(pos_gt_real_np).to(device)
            pos_urdf_loss = F.mse_loss(fk_pos_pred, gt_pos_real)
            # Use same rot formulation for URDF term
            rot_urdf_loss = rot_loss_fn(fk_quat_pred_al, quat_gt)

            # Joint L2 regularizer (scaled space) to prevent extreme joint drift
            joint_reg = (y_hat ** 2).mean()

            # Effective weights
            w_joint_eff     = cfg['w_joint']
            w_pos_eff       = cfg['w_pos']
            w_rot_eff       = cfg['w_rot'] * rot_bump
            w_pos_urdf_eff  = cfg['w_pos_urdf']
            w_rot_urdf_eff  = cfg['w_rot_urdf']

            loss = (w_joint_eff*joint_loss + w_pos_eff*pos_loss + w_rot_eff*rot_loss +
                    w_pos_urdf_eff*pos_urdf_loss + w_rot_urdf_eff*rot_urdf_loss +
                    cfg['lambda_mu_l2']*mu_p_l2 + 0.05*joint_reg)

            optimizer.zero_grad()
            loss.backward()
            if cfg['grad_clip']>0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()

            if ema_decoder is not None:
                ema_decoder.update_parameters(model.decoder)

            totals['loss']+=loss.item(); totals['jmse']+=joint_loss.item()
            totals['pmse']+=pos_loss.item(); totals['rgeod']+=rot_loss.item()
            totals['purdf']+=pos_urdf_loss.item(); totals['rurdf']+=rot_urdf_loss.item()
            totals['mul2']+=mu_p_l2.item(); totals['jreg']+=joint_reg.item()

        scheduler.step()
        n_batches = len(train_loader)
        avg = {k:v/n_batches for k,v in totals.items()}
        print(f"[Epoch {epoch:02d}] loss={avg['loss']:.4f} | JointMSE={avg['jmse']:.4f} | "
              f"PosLoss={avg['pmse']:.4f} | RotSur={avg['rgeod']:.4f}{' rad^2' if epoch>=sq_switch else ' rad'} | "
              f"URDFpos={avg['purdf']:.4f} | URDFrot={avg['rurdf']:.4f}{' rad^2' if epoch>=sq_switch else ' rad'} | "
              f"MuP_L2={avg['mul2']:.5f} | JReg={avg['jreg']:.5f} | bump×={rot_bump:.2f}")

        if epoch % 5 == 0:
            dec_for_val = ema_decoder.module if ema_decoder is not None else model.decoder
            v_mse, v_pos_m, v_rot_deg = validation_step_decoder_only(
                model, dec_for_val, val_loader, robot, left_link, right_link, y_scaler, qoff_L, qoff_R
            )
            print(f"   >>> Decoder-only VAL: jointMSE={v_mse:.4f} | pos={v_pos_m:.4f} m | rot={v_rot_deg:.2f}°")

            # checkpoint by rotation (pos as tiebreaker)
            is_better = (v_rot_deg < best_val['rot_deg']) or \
                        (np.isclose(v_rot_deg, best_val['rot_deg']) and v_pos_m < best_val['pos_m'])
            if is_better:
                best_val = {'rot_deg': v_rot_deg, 'pos_m': v_pos_m}
                _bake_ema_into_decoder(model, ema_decoder)
                torch.save(model.state_dict(), model_path_best)
                print(f"   💾 New BEST (epoch {epoch}) — saved to {model_path_best}")

    # Save after main training (bake EMA)
    _bake_ema_into_decoder(model, ema_decoder)
    torch.save(model.state_dict(), model_path_last)
    print(f"✅ CVAE saved: last → {model_path_last}, best → {model_path_best}")

    # =================== Orientation-focused fine-tune (freeze prior; train decoder with pos/joint constraints) ===================
    print("\n🎯 Orientation fine-tune (freeze prior; train decoder with pos+joint constraints, squared geodesic)...")
    for p in model.prior_net.parameters(): p.requires_grad = False
    for p in model.encoder.parameters(): p.requires_grad = False  # unused, keep frozen

    opt_dec = torch.optim.Adam(model.decoder.parameters(), lr=cfg['ori_finetune_lr'])

    # early-stop on VAL rot with patience
    patience = 10
    pat = 0
    best_ft = {'rot_deg': float('inf'), 'pos_m': float('inf')}
    best_ft_state = None

    for ep in range(cfg['ori_finetune_epochs']):
        model.train(); tot_loss=0.0; tot_rot=0.0; tot_pos=0.0; tot_j=0.0
        for pose_cpu, joint_cpu in train_loader:
            pose  = pose_cpu.to(device, non_blocking=True)
            joint = joint_cpu.to(device, non_blocking=True)

            with torch.no_grad(): mu_p = model.prior_mu(pose)
            y_hat = model.decode(mu_p, pose)

            pos_pred_scaled, quat_pred = fknet(y_hat)
            quat_gt = torch.cat([pose[:,3:7], pose[:,10:14]], dim=1)
            pos_gt_scaled = pose[:, POS_IDX]

            rot_loss = geodesic_rad_sq_multi(quat_pred, quat_gt)  # squared
            pos_loss = F.mse_loss(pos_pred_scaled, pos_gt_scaled)
            j_mse    = F.mse_loss(y_hat, joint)

            # rotation-strong, but keep pos and joints in check
            loss = 4.0*rot_loss + 0.8*pos_loss + 0.05*j_mse

            opt_dec.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
            opt_dec.step()

            if ema_decoder is not None:
                ema_decoder.update_parameters(model.decoder)

            tot_loss += loss.item(); tot_rot += rot_loss.item()
            tot_pos  += pos_loss.item(); tot_j += j_mse.item()

        nb = max(1,len(train_loader))
        print(f"[OriFT {ep+1:02d}/{cfg['ori_finetune_epochs']}] loss={tot_loss/nb:.4f} | "
              f"rot={tot_rot/nb:.4f} rad^2 | pos={tot_pos/nb:.4f} | jMSE={tot_j/nb:.4f}")

        # quick val check (use EMA if present)
        dec_for_val = ema_decoder.module if ema_decoder is not None else model.decoder
        v_mse, v_pos_m, v_rot_deg = validation_step_decoder_only(
            model, dec_for_val, val_loader, robot, left_link, right_link, y_scaler, qoff_L, qoff_R
        )
        print(f"   >>> Post-FT VAL: pos={v_pos_m:.4f} m | rot={v_rot_deg:.2f}°")

        better = (v_rot_deg < best_ft['rot_deg']) or \
                 (np.isclose(v_rot_deg, best_ft['rot_deg']) and v_pos_m < best_ft['pos_m'])
        if better:
            best_ft = {'rot_deg': v_rot_deg, 'pos_m': v_pos_m}
            pat = 0
            _bake_ema_into_decoder(model, ema_decoder)
            best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= patience:
                print(f"   ⏹️ Early stop FT at epoch {ep+1} (best rot {best_ft['rot_deg']:.2f}°)")
                break

    # restore best FT snapshot before final save & save (with EMA baked)
    if best_ft_state is not None:
        model.load_state_dict(best_ft_state)
    _bake_ema_into_decoder(model, ema_decoder)
    torch.save(model.state_dict(), model_path_last)
    torch.save(model.state_dict(), model_path_best)
    print(f"✅ Fine-tuned CVAE saved: last → {model_path_last}, best → {model_path_best}")

if __name__ == '__main__':
    main()
