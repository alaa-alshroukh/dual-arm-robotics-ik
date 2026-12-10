import os, json
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from itertools import combinations

from ripser import ripser
from persim import plot_diagrams

import matplotlib as mpl
import matplotlib.pyplot as plt


mpl.rcParams.update({
    "font.size": 11,         
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 12,

    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,     
    "text.usetex": False,    
})

# ========= Paths (match your CVAE v7 setup) =========
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'processed')
CKPT = os.path.join(BASE, 'checkpoints', 'trained_cvae_7_best.pth')   # <-- CVAE checkpoint
CFG  = os.path.join(BASE, 'best_config_7.json')        # <-- CVAE config
_run_config = os.path.join(os.path.dirname(CKPT), os.path.basename(CFG))
if os.path.isfile(_run_config):
    CFG = _run_config

# ========= Load scalers and validation data =========
x_scaler   = joblib.load(os.path.join(DATA, 'x_scaler_fixed.pkl'))
y_scaler   = joblib.load(os.path.join(DATA, 'y_scaler.pkl'))          # not used here, but kept for parity
pos_scaler = joblib.load(os.path.join(DATA, 'pos_scaler.pkl'))

X_val_s = np.load(os.path.join(DATA, 'X_val_scaled_fixed.npy'))   # (N, 14) pose (scaled as in training input)
y_val_s = np.load(os.path.join(DATA, 'y_val_scaled.npy'))         # (N, joint_dim) joints (scaled) — unused here

# Also keep a "real" version of poses to rebuild conditioning as in training
X_val_real = x_scaler.inverse_transform(X_val_s)  # [Lpos(0:3), Lquat(3:7), Rpos(7:10), Rquat(10:14)]

# ========= Build conditioning tensor exactly like training =========
POS_IDX  = np.r_[0:3, 7:10]
QUAT_IDX = np.r_[3:7, 10:14]

def normalize_quats_np(q8):
    q = q8.copy()
    for s in (slice(0,4), slice(4,8)):
        n = np.linalg.norm(q[..., s], axis=-1, keepdims=True)
        q[..., s] = q[..., s] / np.clip(n, 1e-8, None)
        # (No antipodal canonicalization here to match training evaluate pipeline)
    return q

def stack_pos_quat(pos6, quat8):
    out = np.empty(pos6.shape[:-1] + (14,), dtype=pos6.dtype)
    out[..., 0:3]   = pos6[..., 0:3]
    out[..., 3:7]   = quat8[..., 0:4]
    out[..., 7:10]  = pos6[..., 3:6]
    out[..., 10:14] = quat8[..., 4:8]
    return out

pos_val_real   = X_val_real[..., POS_IDX]
quat_val_real  = normalize_quats_np(X_val_real[..., QUAT_IDX])
pos_val_scaled = pos_scaler.transform(pos_val_real)
X_cond         = stack_pos_quat(pos_val_scaled, quat_val_real).astype(np.float32)  # (N, 14) — same conditioning used in training

# ========= Model (CVAE) =========
with open(CFG, 'r') as f:
    cfg = json.load(f)

class CVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H, pose_dim, joint_dim, latent_dim = (
            cfg['hidden_dim'], cfg['pose_dim'], cfg['joint_dim'], cfg['latent_dim']
        )
        self.prior_tanh = bool(cfg.get('prior_tanh', False))

        # conditional prior μ(z|x)
        self.prior_net = nn.Sequential(
            nn.Linear(pose_dim, H//2), nn.ReLU(), nn.Linear(H//2, latent_dim)
        )

        # decoder (kept for checkpoint compatibility, not used here)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + pose_dim, H),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, joint_dim)
        )

        # unused encoder (present for state_dict compatibility)
        self.encoder = nn.Sequential(
            nn.Linear(pose_dim + joint_dim, H),
            nn.ReLU(), nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, latent_dim)
        )

    def prior_mu(self, pose):
        mu = self.prior_net(pose)
        return torch.tanh(mu) if self.prior_tanh else mu

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CVAE(cfg).to(device)
state = torch.load(CKPT, map_location=device)
# handle checkpoints that wrap state_dict
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
# strip common prefixes if needed
state = {k.replace("module.", "").replace("model.", ""): v for k, v in state.items()}
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:    print("[WARN] Missing keys:", missing[:8], "..." if len(missing) > 8 else "")
if unexpected: print("[WARN] Unexpected keys:", unexpected[:8], "..." if len(unexpected) > 8 else "")
model.eval()

# ========= Collect conditional prior means μ(z|x) for validation set =========
with torch.no_grad():
    Xc_t = torch.tensor(X_cond, dtype=torch.float32, device=device)  # (N, 14)
    mu   = model.prior_mu(Xc_t)                                      # (N, latent_dim)
    Z_full = mu.detach().cpu().numpy()

# ========= Subsample & standardize (better ε behavior) =========
rng = np.random.default_rng(42)
num_samples = min(2000, Z_full.shape[0])
idx = rng.choice(Z_full.shape[0], size=num_samples, replace=False)
Z = Z_full[idx]
Z = StandardScaler().fit_transform(Z)

# ========= Persistent homology in FULL latent space =========
ph = ripser(Z, maxdim=1)   # H0 & H1
diagrams = ph["dgms"]

# ========= Build 2D PCA ONLY for drawing Rips snapshots =========
max_points_for_drawing = 250
if Z.shape[0] > max_points_for_drawing:
    draw_idx = rng.choice(Z.shape[0], size=max_points_for_drawing, replace=False)
    Z_draw = Z[draw_idx]
else:
    Z_draw = Z

Z2 = PCA(n_components=2, random_state=0).fit_transform(Z_draw)

def rips_snapshot_2d(Z2d, eps, ax=None, draw_triangles=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(4,4))
    N = Z2d.shape[0]

    # draw balls
    for i in range(N):
        circ = plt.Circle(Z2d[i], eps, color='lightgray', alpha=0.35, linewidth=0)
        ax.add_patch(circ)

    # edges
    for i, j in combinations(range(N), 2):
        if np.linalg.norm(Z2d[i] - Z2d[j]) <= eps:
            ax.plot([Z2d[i,0], Z2d[j,0]], [Z2d[i,1], Z2d[j,1]], lw=0.8, color='k', alpha=0.6)

    # filled triangles (2-simplices)
    if draw_triangles:
        for i, j, k in combinations(range(N), 3):
            d_ij = np.linalg.norm(Z2d[i] - Z2d[j])
            d_ik = np.linalg.norm(Z2d[i] - Z2d[k])
            d_jk = np.linalg.norm(Z2d[j] - Z2d[k])
            if d_ij <= eps and d_ik <= eps and d_jk <= eps:
                tri = plt.Polygon([Z2d[i], Z2d[j], Z2d[k]],
                                  closed=True, facecolor='#1f77b4', edgecolor=None, alpha=0.25)
                ax.add_patch(tri)

    ax.scatter(Z2d[:,0], Z2d[:,1], s=12, color='k', zorder=3)
    ax.set_aspect('equal', 'box'); ax.axis('off')
    ax.set_title(rf"Rips$_{{{eps:.2f}}}$(μ|x)", fontsize=11)
    return ax

# pick three ε radii from 2D pairwise distances (visualization only)
D2 = pairwise_distances(Z2)
dists = D2[np.triu_indices_from(D2, k=1)]
q1, q2, q3 = np.quantile(dists, [0.15, 0.30, 0.50])
eps_list = [float(q1), float(q2), float(q3)]

# ========= Compose figure: 3 Rips panels + persistence diagram =========
fig = plt.figure(figsize=(14, 4.2))
gs = fig.add_gridspec(1, 4, width_ratios=[1,1,1,1.1], wspace=0.1)

for i, eps in enumerate(eps_list):
    ax = fig.add_subplot(gs[0, i])
    rips_snapshot_2d(Z2, eps, ax=ax, draw_triangles=True)

ax_pd = fig.add_subplot(gs[0, 3])
plot_diagrams(diagrams, ax=ax_pd, show=False)
ax_pd.set_title("Persistence diagram (H0, H1)", fontsize=11)

plt.tight_layout()
out_path = "latent_rips_and_persistence_cvae_val.pdf"
plt.savefig(out_path, bbox_inches="tight")
plt.close(fig)

print(f"✅ Done. Saved figure: {out_path}")

