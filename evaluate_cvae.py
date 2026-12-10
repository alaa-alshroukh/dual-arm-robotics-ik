import os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, joblib
from roboticstoolbox import ERobot

# ---------- Paths (use your run-6 files) ----------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'processed')
URDF = os.path.join(BASE, 'dualarm_hands.urdf')
CKPT = os.path.join(BASE, 'checkpoints', 'trained_cvae_7_best.pth')
CFG  = os.path.join(BASE, 'best_config_7.json')
_run_config = os.path.join(os.path.dirname(CKPT), os.path.basename(CFG))
if os.path.isfile(_run_config):
    CFG = _run_config

# ---------- Load scalers & splits ----------
x_scaler = joblib.load(os.path.join(DATA,'x_scaler_fixed.pkl'))
y_scaler = joblib.load(os.path.join(DATA,'y_scaler.pkl'))
pos_scaler = joblib.load(os.path.join(DATA,'pos_scaler.pkl'))


X_s  = np.load(os.path.join(DATA,'X_test_scaled_fixed.npy'))
y_s  = np.load(os.path.join(DATA,'y_test_scaled.npy'))


# ---------- Rebuild conditioning EXACTLY like training ----------
# Pose layout: [L_pos(0:3), L_quat(3:7), R_pos(7:10), R_quat(10:14)]
POS_IDX  = np.r_[0:3, 7:10]     # 6 dims
QUAT_IDX = np.r_[3:7, 10:14]    # 8 dims

def split_pos_quat(pose): return pose[..., POS_IDX], pose[..., QUAT_IDX]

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

# Recover REAL dataset pose, then build conditioning: pos->pos_scaler, quat->unit
X_real = x_scaler.inverse_transform(X_s)
pos_real, quat_real = split_pos_quat(X_real)
quat_real = normalize_quats_np(quat_real)
pos_scaled = pos_scaler.transform(pos_real)
X_cond = stack_pos_quat(pos_scaled, quat_real)  # (N,14)  

# ---------- Model ----------
with open(CFG) as f: cfg = json.load(f)

class CVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H, pose_dim, joint_dim, latent_dim = (
            cfg['hidden_dim'], cfg['pose_dim'], cfg['joint_dim'], cfg['latent_dim']
        )
        self.prior_tanh = bool(cfg.get('prior_tanh', False))
        self.prior_net = nn.Sequential(
            nn.Linear(pose_dim, H//2), nn.ReLU(), nn.Linear(H//2, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + pose_dim, H),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, joint_dim)
        )
        # keep encoder for state_dict compatibility
        self.encoder = nn.Sequential(
            nn.Linear(pose_dim + joint_dim, H), nn.ReLU(),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, latent_dim)
        )
    def prior_mu(self, pose):
        m = self.prior_net(pose)
        return torch.tanh(m) if self.prior_tanh else m
    def decode(self, z, pose): return self.decoder(torch.cat([z, pose], dim=1))
    def encode_mu(self, pose, joint): return self.encoder(torch.cat([pose, joint], dim=1))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CVAE(cfg).to(device)
state = torch.load(CKPT, map_location=device)
if isinstance(state, dict) and 'state_dict' in state:
    model.load_state_dict(state['state_dict'], strict=False)
else:
    model.load_state_dict(state, strict=False)
model.eval()

# ---------- URDF & quat utils ----------
robot = ERobot.URDF(URDF)
L = robot.link_dict['left_lbr_iiwa_link_7']; R = robot.link_dict['right_lbr_iiwa_link_7']

def mat2quat(T):
    Rm=T[:3,:3]; q=np.empty(4)
    tr=np.trace(Rm)
    if tr>0:
        s=0.5/np.sqrt(tr+1.0); q[3]=0.25/s
        q[0]=(Rm[2,1]-Rm[1,2])*s; q[1]=(Rm[0,2]-Rm[2,0])*s; q[2]=(Rm[1,0]-Rm[0,1])*s
    else:
        if Rm[0,0]>Rm[1,1] and Rm[0,0]>Rm[2,2]:
            s=2.0*np.sqrt(1.0+Rm[0,0]-Rm[1,1]-Rm[2,2]); q[3]=(Rm[2,1]-Rm[1,2])/s; q[0]=0.25*s
            q[1]=(Rm[0,1]+Rm[1,0])/s; q[2]=(Rm[0,2]+Rm[2,0])/s
        elif Rm[1,1]>Rm[2,2]:
            s=2.0*np.sqrt(1.0+Rm[1,1]-Rm[0,0]-Rm[2,2]); q[3]=(Rm[0,2]-Rm[2,0])/s; q[0]=(Rm[0,1]+Rm[1,0])/s
            q[1]=0.25*s; q[2]=(Rm[1,2]+Rm[2,1])/s
        else:
            s=2.0*np.sqrt(1.0+Rm[2,2]-Rm[0,0]-Rm[1,1]); q[3]=(Rm[1,0]-Rm[0,1])/s; q[0]=(Rm[0,2]+Rm[2,0])/s
            q[1]=(Rm[1,2]+Rm[2,1])/s; q[2]=0.25*s
    return q/np.linalg.norm(q)

def fk_pose14(q14):
    robot.q = q14
    TL=robot.fkine(robot.q, end=L.name).A; TR=robot.fkine(robot.q, end=R.name).A
    return np.r_[TL[:3,3], mat2quat(TL), TR[:3,3], mat2quat(TR)]

def qnorm(q): n=np.linalg.norm(q); return q/np.maximum(n,1e-8)
def qmul(a,b):
    x1,y1,z1,w1=a; x2,y2,z2,w2=b
    return np.array([w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2,
                     w1*w2-x1*x2-y1*y2-z1*z2], dtype=float)
def angle_deg(qp, qt):
    qp=qnorm(qp); qt=qnorm(qt)
    dot=abs(np.dot(qp,qt)); dot=np.clip(dot,-1.0,1.0)
    return 2.0*np.arccos(dot)*180.0/np.pi

# ---------- Predict joints deterministically ----------
with torch.no_grad():
    Xc = torch.tensor(X_cond, dtype=torch.float32, device=device)
    z  = model.prior_mu(Xc)
    y_pred_s = model.decode(z, Xc).cpu().numpy()

# inverse-scale predicted joints to "real" units
y_pred_real = y_scaler.inverse_transform(y_pred_s)

# ---------- Estimate constant wrist orientation offsets (FROM PREDICTED vs DATASET) ----------
def estimate_offsets(q_pred_real, X_pose_real, n_fit=4000):
    n=min(n_fit, len(q_pred_real))
    idx=np.random.default_rng(42).permutation(len(q_pred_real))[:n]
    def collect(quat_slice):
        src=[]; tgt=[]
        for i in idx:
            pose=fk_pose14(q_pred_real[i]); src.append(pose[quat_slice]); tgt.append(X_pose_real[i, quat_slice])
        src=np.array(src); tgt=np.array(tgt)
        src=src/np.linalg.norm(src,axis=1,keepdims=True); tgt=tgt/np.linalg.norm(tgt,axis=1,keepdims=True)
        rel = np.array([qmul(tgt[j], np.array([-src[j,0], -src[j,1], -src[j,2], src[j,3]])) for j in range(len(src))])
        rel *= np.sign(rel[:,3:4])
        m=np.mean(rel,axis=0); return qnorm(m)
    dL=collect(slice(3,7)); dR=collect(slice(10,14))
    return dL, dR

# ---------- Evaluate (like your CWWAE eval) ----------
def evaluate(qs_real, X_pose_real, use_calib=False, calibration=None):
    if use_calib: dL,dR = calibration
    else: dL,dR = np.array([0,0,0,1]), np.array([0,0,0,1])

    pos_e=[]; rotL=[]; rotR=[]
    for i in range(len(qs_real)):
        fk=fk_pose14(qs_real[i])
        pL_t=X_pose_real[i,0:3]; qL_t=X_pose_real[i,3:7]
        pR_t=X_pose_real[i,7:10]; qR_t=X_pose_real[i,10:14]
        epos=0.5*(np.linalg.norm(fk[0:3]-pL_t)+np.linalg.norm(fk[7:10]-pR_t))
        pos_e.append(epos)
        qL= qmul(dL, fk[3:7]); qR= qmul(dR, fk[10:14])
        rotL.append(angle_deg(qL, qL_t)); rotR.append(angle_deg(qR, qR_t))
    pos_e=np.array(pos_e); rotL=np.array(rotL); rotR=np.array(rotR)
    rot=0.5*(rotL+rotR)
    def s(x): return np.mean(x), np.median(x), np.percentile(x,95)
    mp, mdp, p95p = s(pos_e); mr, mdr, p95r = s(rot)
    mL, mdL, p95L = s(rotL); mR, mdR, p95R = s(rotR)
    print(f"\n=== CVAE eval (calib={use_calib}) ===")
    print(f"Pos (m): mean {mp:.4f} | median {mdp:.4f} | p95 {p95p:.4f}")
    print(f"Rot (deg): mean {mr:.2f} | median {mdr:.2f} | p95 {p95r:.2f}")
    print(f"  Left rot:  mean {mL:.2f} | median {mdL:.2f} | p95 {p95L:.2f}")
    print(f"  Right rot: mean {mR:.2f} | median {mdR:.2f} | p95 {p95R:.2f}")

# Run both, like CWWAE
# Fit calibration on validation predictions only, never on test targets.
X_val_real = x_scaler.inverse_transform(np.load(os.path.join(DATA, 'X_val_scaled_fixed.npy')))
X_val_cond = stack_pos_quat(pos_scaler.transform(X_val_real[..., POS_IDX]), normalize_quats_np(X_val_real[..., QUAT_IDX]))
with torch.no_grad():
    Xv = torch.tensor(X_val_cond, dtype=torch.float32, device=device)
    y_val_pred = y_scaler.inverse_transform(model.decode(model.prior_mu(Xv), Xv).cpu().numpy())
calibration = estimate_offsets(y_val_pred, X_val_real)
evaluate(y_pred_real, X_real, use_calib=True, calibration=calibration)
evaluate(y_pred_real, X_real, use_calib=False)

