# Rotation-focused C-WWAE training:
# - Wider FKNet (1536) with extra block
# - SmoothL1 position + (geodesic + cosine) quaternion loss
# - Rotation-first weights (strong URDF-rot)
# - Short latent-noise warmup that turns off early

import os, json, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, joblib
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import StepLR
from roboticstoolbox import ERobot

# =================== Paths ===================
base_dir   = os.path.dirname(os.path.abspath(__file__))
data_dir   = os.path.join(base_dir, 'processed')

ckpt_root = os.path.join(base_dir, 'checkpoints')
os.makedirs(ckpt_root, exist_ok=True)
model_path_best          = os.path.join(ckpt_root, 'trained_cwae_11_best.pth')
model_path_last          = os.path.join(ckpt_root, 'trained_cwae_11_last.pth')
model_path_best_distill  = os.path.join(ckpt_root, 'trained_cwae_11_best_priorfinetune.pth')
model_path_last_distill  = os.path.join(ckpt_root, 'trained_cwae_11_last_priorfinetune.pth')

fknet_path_best = os.path.join(ckpt_root, 'trained_fknet_rotfirst_best.pth')
fknet_path_last = os.path.join(ckpt_root, 'trained_fknet_rotfirst_last.pth')

config_path = os.path.join(ckpt_root, 'best_config_11.json')
urdf_path   = os.path.join(base_dir, 'dualarm_hands.urdf')

x_scaler_path   = os.path.join(data_dir, 'x_scaler_fixed.pkl')
y_scaler_path   = os.path.join(data_dir, 'y_scaler.pkl')
pos_scaler_path = os.path.join(data_dir, 'pos_scaler.pkl')

# =================== Repro ===================
def set_seed(s=1337):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
set_seed(1337)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =================== Indices + helpers ===================
POS_IDX  = np.r_[0:3,7:10]
QUAT_IDX = np.r_[3:7,10:14]

def split_pos_quat(pose):
    return pose[..., POS_IDX], pose[..., QUAT_IDX]

def stack_pos_quat(pos6, quat8):
    out = np.empty(pos6.shape[:-1] + (14,), dtype=pos6.dtype)
    out[...,0:3]=pos6[...,0:3]; out[...,3:7]=quat8[...,0:4]
    out[...,7:10]=pos6[...,3:6]; out[...,10:14]=quat8[...,4:8]
    return out

def normalize_quats_np(q8, eps=1e-8):
    q=q8.copy()
    for s in (slice(0,4), slice(4,8)):
        n=np.linalg.norm(q[...,s],axis=-1,keepdims=True)
        q[...,s]=q[...,s]/np.maximum(n,eps)
    return q

def normalize_quats_torch(q8, eps=1e-8):
    L=q8[:,0:4]; R=q8[:,4:8]
    L=L/L.norm(dim=1,keepdim=True).clamp_min(eps)
    R=R/R.norm(dim=1,keepdim=True).clamp_min(eps)
    return torch.cat([L,R],dim=1)

# robust geodesic (xyzw), batched for (L|R)
def geodesic_rad_multi(qp8, qt8, eps=1e-8):
    B=qp8.shape[0]
    qp=qp8.view(B*2,4); qt=qt8.view(B*2,4)
    qp=qp/qp.norm(dim=-1,keepdim=True).clamp_min(eps)
    qt=qt/qt.norm(dim=-1,keepdim=True).clamp_min(eps)
    dot=(qp*qt).sum(-1).abs().clamp(max=1.0-1e-7)
    return (2.0*torch.arccos(dot)).mean()

# cosine (1 - |dot|) — smooth around small angles; complements geodesic
def quat_cosine_loss(qp8, qt8, eps=1e-8):
    B=qp8.shape[0]
    qp=qp8.view(B*2,4); qt=qt8.view(B*2,4)
    qp=qp/qp.norm(dim=-1,keepdim=True).clamp_min(eps)
    qt=qt/qt.norm(dim=-1,keepdim=True).clamp_min(eps)
    dot=(qp*qt).sum(-1).abs().clamp(0.0,1.0)
    return (1.0 - dot).mean()

# =================== Data ===================
X_train_scaled = np.load(os.path.join(data_dir,'X_train_scaled_fixed.npy'))
X_val_scaled   = np.load(os.path.join(data_dir,'X_val_scaled_fixed.npy'))
y_train_scaled = np.load(os.path.join(data_dir,'y_train_scaled.npy'))
y_val_scaled   = np.load(os.path.join(data_dir,'y_val_scaled.npy'))

x_scaler = joblib.load(x_scaler_path)
y_scaler = joblib.load(y_scaler_path)

X_train_real = x_scaler.inverse_transform(X_train_scaled)
X_val_real   = x_scaler.inverse_transform(X_val_scaled)

pos_train_real, quat_train_real = split_pos_quat(X_train_real)
pos_val_real,   quat_val_real   = split_pos_quat(X_val_real)

quat_train_real = normalize_quats_np(quat_train_real)
quat_val_real   = normalize_quats_np(quat_val_real)

if os.path.exists(pos_scaler_path):
    pos_scaler = joblib.load(pos_scaler_path)
else:
    from sklearn.preprocessing import StandardScaler
    pos_scaler = StandardScaler().fit(pos_train_real)
    os.makedirs(os.path.dirname(pos_scaler_path), exist_ok=True)
    joblib.dump(pos_scaler, pos_scaler_path)

pos_train_scaled = pos_scaler.transform(pos_train_real)
pos_val_scaled   = pos_scaler.transform(pos_val_real)

X_train_cond = stack_pos_quat(pos_train_scaled, quat_train_real)
X_val_cond   = stack_pos_quat(pos_val_scaled,   quat_val_real)

X_train = torch.tensor(X_train_cond, dtype=torch.float32)
X_val   = torch.tensor(X_val_cond,   dtype=torch.float32)
y_train = torch.tensor(y_train_scaled, dtype=torch.float32)
y_val   = torch.tensor(y_val_scaled,   dtype=torch.float32)

BATCH_SIZE=256
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_loader   = DataLoader(TensorDataset(X_val,   y_val),   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

# =================== URDF ===================
def matrix_to_quaternion(T):
    R=T[:3,:3]; q=np.empty(4); tr=np.trace(R)
    if tr>0:
        s=0.5/np.sqrt(tr+1.0); q[3]=0.25/s
        q[0]=(R[2,1]-R[1,2])*s; q[1]=(R[0,2]-R[2,0])*s; q[2]=(R[1,0]-R[0,1])*s
    else:
        if R[0,0]>R[1,1] and R[0,0]>R[2,2]:
            s=2.0*np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2]); q[3]=(R[2,1]-R[1,2])/s; q[0]=0.25*s
            q[1]=(R[0,1]+R[1,0])/s; q[2]=(R[0,2]+R[2,0])/s
        elif R[1,1]>R[2,2]:
            s=2.0*np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2]); q[3]=(R[0,2]-R[2,0])/s; q[0]=(R[0,1]+R[1,0])/s
            q[1]=0.25*s; q[2]=(R[1,2]+R[2,1])/s
        else:
            s=2.0*np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1]); q[3]=(R[1,0]-R[0,1])/s; q[0]=(R[0,2]+R[2,0])/s
            q[1]=(R[1,2]+R[2,1])/s; q[2]=0.25*s
    q/=np.linalg.norm(q); return q

def urdf_pose_real(robot, q_real, L, R):
    robot.q = q_real
    TL=robot.fkine(q_real, end=L.name).A
    TR=robot.fkine(q_real, end=R.name).A
    return np.r_[TL[:3,3], matrix_to_quaternion(TL), TR[:3,3], matrix_to_quaternion(TR)]

# =================== Models ===================
class CWWAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H, pose_dim, joint_dim, latent = cfg['hidden_dim'], cfg['pose_dim'], cfg['joint_dim'], cfg['latent_dim']
        self.enc = nn.Sequential(nn.Linear(pose_dim+joint_dim, H), nn.ReLU(),
                                 nn.Linear(H, H), nn.ReLU())
        self.enc_mu   = nn.Linear(H, latent)
        self.enc_logv = nn.Linear(H, latent)
        self.prior_x  = nn.Sequential(nn.Linear(pose_dim, H//2), nn.ReLU(),
                                      nn.Linear(H//2, H//2), nn.ReLU(),
                                      nn.Linear(H//2, latent))
        self.dec = nn.Sequential(nn.Linear(latent+pose_dim, H), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(H, H), nn.ReLU(),
                                 nn.Linear(H, joint_dim))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def encode(self, pose, joint):
        h=self.enc(torch.cat([pose,joint],dim=1))
        return self.enc_mu(h), self.enc_logv(h)

    def reparam(self, mu, logv):
        std=torch.exp(0.5*logv); return mu + std*torch.randn_like(std)

    def prior_mu(self, pose): return self.prior_x(pose)
    def decode(self, z, pose): return self.dec(torch.cat([z,pose],dim=1))

class FKNet(nn.Module):
    def __init__(self, joint_dim=14, hidden=1536):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(joint_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),  # extra block
        )
        self.head_pos  = nn.Linear(hidden, 6)
        self.head_quat = nn.Linear(hidden, 8)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, q_scaled):
        h=self.backbone(q_scaled)
        pos=self.head_pos(h)
        q8 =self.head_quat(h)
        L = F.normalize(q8[:,0:4], dim=1)
        R = F.normalize(q8[:,4:8], dim=1)
        return pos, torch.cat([L,R], dim=1)

# =================== Validation ===================
@torch.no_grad()
def validation_step_decoder_only(model, val_loader, robot, L, R, y_scaler):
    model.eval()
    jmse=0.0; pos_m=0.0; rot_deg=0.0; nb=0
    for pose, joint in val_loader:
        pose=pose.to(device); joint=joint.to(device)
        z = model.prior_mu(pose)
        y_pred = model.decode(z, pose)
        jmse += F.mse_loss(y_pred, joint).item(); nb += 1
        jp = y_scaler.inverse_transform(y_pred.cpu().numpy())
        jt = y_scaler.inverse_transform(joint.cpu().numpy())
        pe, re = 0.0, 0.0
        for i in range(pose.size(0)):
            Pp = urdf_pose_real(robot, jp[i], L, R)
            Pt = urdf_pose_real(robot, jt[i], L, R)
            pe += 0.5*(np.linalg.norm(Pp[0:3]-Pt[0:3]) + np.linalg.norm(Pp[7:10]-Pt[7:10]))
            # geodesic per-wrist
            def g(q1,q2):
                a = q1/np.linalg.norm(q1); b = q2/np.linalg.norm(q2)
                d = np.clip(abs(np.dot(a,b)), 0.0, 1.0)
                return 2.0*np.arccos(d)*180.0/np.pi
            re += 0.5*(g(Pp[3:7],Pt[3:7]) + g(Pp[10:14],Pt[10:14]))
        pos_m += pe/pose.size(0); rot_deg += re/pose.size(0)
    return jmse/max(1,nb), pos_m/max(1,nb), rot_deg/max(1,nb)

# =================== Training ===================
def main():
    cfg = {
        'joint_dim':14, 'pose_dim':14, 'latent_dim':64, 'hidden_dim':1024,
        'learning_rate':1e-3,
        # Rotation-first weights (URDF rot strong; keep pos reasonable)
        'w_joint': 2.0,
        'w_pos':   12.0,
        'w_rot':   4.0,
        'w_pos_urdf': 8.0,
        'w_rot_urdf': 20.0,
        # dual-rot blend inside loss (geodesic + alpha * cosine)
        'alpha_cos': 0.4,
        # latent noise warmup (turn off early)
        'mu_noise_init': 0.03,
        'mu_noise_off_frac': 0.35,
        # W2 & MMD modest (stability, not dominance)
        'lambda_w2': 5e-3,
        'lambda_mmd': 8e-3,
        # distill prior to encoder mean
        'beta_zprior': 0.75,
        'beta_reverse': 0.05,
        # FKNet schedule
        'fk_pretrain_epochs': 25,
        'fk_consistency_epochs': 6,
        'epochs': 80,
        'grad_clip': 1.0
    }
    os.makedirs(os.path.dirname(model_path_best), exist_ok=True)
    with open(config_path,'w') as f: json.dump(cfg,f,indent=2)
    print(f"✅ Saved config to {config_path}")

    # Robot + links
    robot = ERobot.URDF(urdf_path)
    L = robot.link_dict['left_lbr_iiwa_link_7']
    R = robot.link_dict['right_lbr_iiwa_link_7']

    # --- Build
    model = CWWAE(cfg).to(device)
    fknet = FKNet(joint_dim=cfg['joint_dim'], hidden=1536).to(device)

    # --- FKNet pretrain (SmoothL1 pos + dual quat loss)
    opt_fk = torch.optim.Adam(fknet.parameters(), lr=2e-3, weight_decay=1e-5)
    best_fk=float('inf'); best_state=None
    for ep in range(cfg['fk_pretrain_epochs']):
        fknet.train(); tot=0.0
        for Xb, Yb in train_loader:
            Xb=Xb.to(device); Yb=(Yb + 0.01*torch.randn_like(Yb)).to(device)
            pos_gt = Xb[:, POS_IDX]
            quat_gt= torch.cat([Xb[:,3:7], Xb[:,10:14]], dim=1)
            pos_pred, quat_pred = fknet(Yb)
            pos_loss = F.smooth_l1_loss(pos_pred, pos_gt, beta=0.02)
            geod = geodesic_rad_multi(quat_pred, quat_gt)
            cos  = quat_cosine_loss(quat_pred, quat_gt)
            loss = pos_loss + geod + 0.4*cos
            opt_fk.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fknet.parameters(),1.0)
            opt_fk.step(); tot += loss.item()
        avg=tot/len(train_loader)
        print(f"[FKNet pretrain] ep {ep+1:02d}/{cfg['fk_pretrain_epochs']} loss={avg:.4f}")
        if avg<best_fk:
            best_fk=avg; best_state={k:v.detach().cpu().clone() for k,v in fknet.state_dict().items()}
            torch.save({'state_dict': fknet.state_dict()}, fknet_path_best)

    # --- FKNet consistency
    for g in opt_fk.param_groups: g['lr']=1e-3
    for ep in range(cfg['fk_consistency_epochs']):
        fknet.train(); tot=0.0
        for Xb, Yb in train_loader:
            Xb=Xb.to(device); Yb=Yb.to(device)
            pos_gt = Xb[:, POS_IDX]
            quat_gt= torch.cat([Xb[:,3:7], Xb[:,10:14]], dim=1)
            pos_pred, quat_pred = fknet(Yb)
            loss = F.smooth_l1_loss(pos_pred, pos_gt, beta=0.02) \
                   + geodesic_rad_multi(quat_pred, quat_gt) + 0.4*quat_cosine_loss(quat_pred, quat_gt)
            opt_fk.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fknet.parameters(),1.0)
            opt_fk.step(); tot+=loss.item()
        print(f"[FKNet URDF-consistency] ep {ep+1:02d}/{cfg['fk_consistency_epochs']} loss={tot/len(train_loader):.4f}")

    if best_state is not None: fknet.load_state_dict(best_state)
    torch.save({'state_dict': fknet.state_dict()}, fknet_path_last)
    torch.save({'state_dict': fknet.state_dict()}, fknet_path_best)
    print(f"✅ FKNet saved to {fknet_path_last} and {fknet_path_best}")

    # Freeze FKNet
    fknet.eval(); [setattr(p,'requires_grad',False) for p in fknet.parameters()]

    # --- Optimizer
    opt = torch.optim.Adam([
        {'params': model.enc.parameters(), 'lr': cfg['learning_rate']},
        {'params': model.enc_mu.parameters(), 'lr': cfg['learning_rate']},
        {'params': model.enc_logv.parameters(), 'lr': cfg['learning_rate']},
        {'params': model.prior_x.parameters(), 'lr': cfg['learning_rate']},
        {'params': model.dec.parameters(), 'lr': cfg['learning_rate']},
    ])
    sch = StepLR(opt, step_size=10, gamma=0.9)

    best_val_rot = float('inf')
    for epoch in range(cfg['epochs']):
        model.train()
        # latent-noise schedule (off early)
        frac = epoch / max(1, cfg['epochs']-1)
        mu_noise = cfg['mu_noise_init'] * max(0.0, 1.0 - frac/cfg['mu_noise_off_frac'])

        totals = dict(loss=0,jmse=0,pmse=0,rgeod=0,rcos=0,purdf=0,rurdf=0,w2=0,mmd=0,zp=0)
        for Xb, Yb in train_loader:
            pose = Xb.to(device); joint = Yb.to(device)

            mu, logv = model.encode(pose, joint)
            z  = model.reparam(mu, logv)
            if mu_noise>0: z = z + mu_noise*torch.randn_like(z)

            y_hat = model.decode(z, pose)

            pos_pred, quat_pred = fknet(y_hat)
            pos_gt = pose[:, POS_IDX]
            quat_gt= torch.cat([pose[:,3:7], pose[:,10:14]], dim=1)

            joint_loss = F.mse_loss(y_hat, joint)
            pos_loss   = F.smooth_l1_loss(pos_pred, pos_gt, beta=0.02)
            geod_loss  = geodesic_rad_multi(quat_pred, quat_gt)
            cos_loss   = quat_cosine_loss(quat_pred, quat_gt)
            rot_sur    = geod_loss + cfg['alpha_cos']*cos_loss

            # URDF rot/pos from predicted joints (compare to dataset pose)
            with torch.no_grad():
                y_hat_real = y_scaler.inverse_transform(y_hat.detach().cpu().numpy())
                pos_gt_real = pos_scaler.inverse_transform(pos_gt.detach().cpu().numpy())
            fk_pos=[]; fk_quat=[]
            for i in range(y_hat_real.shape[0]):
                P = urdf_pose_real(robot, y_hat_real[i], L, R)
                fk_pos.append(np.r_[P[0:3], P[7:10]])
                fk_quat.append(np.r_[P[3:7], P[10:14]])
            fk_pos_t  = torch.tensor(np.stack(fk_pos), dtype=torch.float32, device=device)
            fk_quat_t = normalize_quats_torch(torch.tensor(np.stack(fk_quat), dtype=torch.float32, device=device))

            pos_urdf = F.smooth_l1_loss(fk_pos_t, torch.tensor(pos_gt_real, dtype=torch.float32, device=device), beta=0.01)
            rot_urdf = geodesic_rad_multi(fk_quat_t, quat_gt) + cfg['alpha_cos']*quat_cosine_loss(fk_quat_t, quat_gt)

            # W2 + MMD
            zc = z - z.mean(dim=0, keepdim=True)
            var = (zc**2).mean(dim=0).clamp_min(1e-5)
            w2_pen = (z.mean(dim=0)**2).sum() + var.sum() + z.size(1) - 2.0*torch.sqrt(var).sum()
            z_ref = torch.randn_like(z)
            # light MMD
            def rbf(x,y,sigmas=(0.5,1.0,2.0,4.0)):
                x2=(x**2).sum(1,keepdim=True); y2=(y**2).sum(1,keepdim=True); xy=x@y.t()
                d2=(x2-2*xy+y2.t()).clamp_min(0.0); k=0.0
                for s in sigmas: k = k + torch.exp(-0.5*d2/(s**2))
                return k
            Kxx=rbf(z,z); Kyy=rbf(z_ref,z_ref); Kxy=rbf(z,z_ref)
            n=z.size(0); mask=(~torch.eye(n,device=z.device,dtype=torch.bool)).float()
            mmd = (Kxx*mask).sum()/(n*(n-1)+1e-8) + (Kyy*mask).sum()/(n*(n-1)+1e-8) - 2*Kxy.mean()

            z_prior = model.prior_mu(pose)
            zprior  = F.mse_loss(z_prior, mu.detach()) + 0.05*F.mse_loss(mu, z_prior.detach())

            wj, wp, wr = cfg['w_joint'], cfg['w_pos'], cfg['w_rot']
            wpu, wru   = cfg['w_pos_urdf'], cfg['w_rot_urdf']

            loss = (wj*joint_loss + wp*pos_loss + wr*rot_sur +
                    wpu*pos_urdf + wru*rot_urdf +
                    cfg['lambda_w2']*w2_pen + cfg['lambda_mmd']*mmd +
                    cfg['beta_zprior']*zprior)

            opt.zero_grad(); loss.backward()
            if cfg['grad_clip']>0: torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            opt.step()

            totals['loss']+=loss.item(); totals['jmse']+=joint_loss.item()
            totals['pmse']+=pos_loss.item(); totals['rgeod']+=geod_loss.item(); totals['rcos']+=cos_loss.item()
            totals['purdf']+=pos_urdf.item(); totals['rurdf']+=rot_urdf.item()
            totals['w2']+=w2_pen.item(); totals['mmd']+=mmd.item(); totals['zp']+=zprior.item()

        sch.step()
        n=len(train_loader)
        print(f"[Epoch {epoch:02d}] loss={totals['loss']/n:.4f} | JointMSE={totals['jmse']/n:.4f} | "
              f"Pos={totals['pmse']/n:.4f} | Rot(geo)={totals['rgeod']/n:.4f} rad | Rot(cos)={totals['rcos']/n:.4f} | "
              f"URDFpos={totals['purdf']/n:.4f} | URDFrot={totals['rurdf']/n:.4f} | "
              f"W2={totals['w2']/n:.4f} | MMD={totals['mmd']/n:.4f} | Zprior={totals['zp']/n:.4f} | mu_noise={mu_noise:.3f}")

        if epoch % 5 == 0:
            jm, pm, rd = validation_step_decoder_only(model, val_loader, robot, L, R, y_scaler)
            print(f"   >>> Decoder-only VAL: jointMSE={jm:.4f} | pos={pm:.4f} m | rot={rd:.2f}°")
            if rd < best_val_rot:  # select by rotation now
                best_val_rot = rd
                torch.save(model.state_dict(), model_path_best)
                print(f"   💾 New BEST (epoch {epoch}) — saved to {model_path_best}")

    torch.save(model.state_dict(), model_path_last)
    print(f"✅ C-WWAE saved: last → {model_path_last}, best → {model_path_best}")

    # -------- Prior-only distillation (keeps deterministic decode tight) --------
    print("\n🔧 Prior-only distillation...")
    for p in list(model.enc.parameters())+list(model.enc_mu.parameters())+list(model.enc_logv.parameters())+list(model.dec.parameters()):
        p.requires_grad=False
    opt_pri = torch.optim.Adam(model.prior_x.parameters(), lr=5e-4, weight_decay=1e-5)

    for ep in range(6):
        tot=0.0
        for xb,yb in train_loader:
            xb=xb.to(device); yb=yb.to(device)
            with torch.no_grad(): mu,_ = model.encode(xb,yb)
            mu_pri = model.prior_mu(xb)
            loss = F.mse_loss(mu_pri, mu)
            opt_pri.zero_grad(); loss.backward(); opt_pri.step(); tot+=loss.item()
        jm, pm, rd = validation_step_decoder_only(model, val_loader, robot, L, R, y_scaler)
        print(f"[prior-distill {ep+1}/6] loss={tot/len(train_loader):.4f} | VAL pos={pm:.4f} m | rot={rd:.2f}°")
        torch.save(model.state_dict(), model_path_best_distill)
    torch.save(model.state_dict(), model_path_last_distill)
    print(f"✅ Prior-only distillation saved: last → {model_path_last_distill}, best → {model_path_best_distill}")

if __name__ == '__main__':
    main()
