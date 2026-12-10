"""
Topology analysis for CWWAE model using ripser/persim.

Performs:
  A) End-effector translation (topology vs pose path)
  B) Same pose, multiple joint configurations (redundancy/branches)

Outputs:
  - PNG/PGF plots for persistence landscapes (H0/H1)
  - CSVs of consecutive landscape distances (translation)
  - CSVs of raw persistence diagrams (redundancy)

Dependencies:
  pip install numpy torch joblib scikit-learn ripser persim matplotlib
"""

import os, json, argparse
from pathlib import Path

import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from ripser import ripser

import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Matplotlib defaults (readable in thesis) ----
mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,

    # PGF export: render text with LaTeX fonts (if available)
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "font.family": "serif",
})

# =========================
# Paths & defaults (edit)
# =========================
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'processed')
URDF = os.path.join(BASE, 'dualarm_hands.urdf')  # not used directly in PH

CKPT = os.path.join(BASE, 'checkpoints', 'trained_cwae_11_best_priorfinetune.pth')
CFG  = os.path.join(BASE, 'best_config_11.json')
_run_config = os.path.join(os.path.dirname(CKPT), os.path.basename(CFG))
if os.path.isfile(_run_config):
    CFG = _run_config

OUTDIR = "./latent_topology_out"

# Latent sampling noise around prior_mu (IMPORTANT)
LATENT_NOISE_STD = 0.5  

# Translation analysis settings
TRANS_STEPS        = 15
TRANS_SAMPLES_PER  = 1000  # latent samples per pose (before subsampling)
TRANS_SUBSAMPLE    = 1500  # max points kept for PH (per pose)
TRANS_MAX_HOM_DIM  = 1     # H0 and H1
TRANS_LANDSCAPE_K  = 5     # first k landscapes
TRANS_LANDSCAPE_B  = 400   # discretization bins

# Redundancy analysis settings
RED_SAMPLES        = 4000  # latent samples at fixed pose (before subsampling)
RED_SUBSAMPLE      = 2000
RED_MAX_HOM_DIM    = 2     # H0/H1/H2 (H0+H1 most useful)
RED_LANDSCAPE_K    = 5
RED_LANDSCAPE_B    = 400

# =========================
# Utilities
# =========================
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def normalize_quats_np(q8):
    q = q8.copy()
    for s in (slice(0,4), slice(4,8)):
        n = np.linalg.norm(q[..., s], axis=-1, keepdims=True)
        q[..., s] = q[..., s] / np.clip(n, 1e-8, None)
    return q

def savefig_smart(path):
    """Save .pgf without dpi; others as high-dpi raster. If PGF fails, fall back to PDF."""
    from matplotlib.backends.backend_pgf import LatexError
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pgf":
            plt.savefig(path, bbox_inches="tight")
        else:
            plt.savefig(path, dpi=300, bbox_inches="tight")
    except LatexError as e:
        # Fallback to PDF vector if LaTeX packages are missing on this machine
        alt = os.path.splitext(path)[0] + ".pdf"
        print(f"[WARN] PGF export failed ({e}). Saving vector PDF instead: {alt}")
        plt.savefig(alt, bbox_inches="tight")

def stack_pos_quat(pos6, quat8):
    out = np.empty(pos6.shape[:-1] + (14,), dtype=pos6.dtype)
    out[..., 0:3]   = pos6[..., 0:3]
    out[..., 3:7]   = quat8[..., 0:4]
    out[..., 7:10]  = pos6[..., 3:6]
    out[..., 10:14] = quat8[..., 4:8]
    return out

def standardize_points(X):
    return StandardScaler().fit_transform(X)

def sub_sample(X, n=1500, rng=None):
    rng = np.random.default_rng(None if rng is None else rng)
    if len(X) <= n:
        return X
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx]

def ripser_diagram(point_cloud, maxdim=2, metric='euclidean', thresh=None):
    X = np.asarray(point_cloud, dtype=float)

    # 1) Ensure 2D point cloud
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # 2) If square (NxN), Ripser assumes distance matrix; force point cloud
    if X.ndim == 2 and X.shape[0] == X.shape[1] and metric != 'precomputed':
        # append a tiny noise column to break squareness without changing geometry
        eps = 1e-12 * np.random.randn(X.shape[0], 1)
        X = np.hstack([X, eps])

    # 3) Ripser DM backend wants a real number; use +inf when None
    T = np.inf if thresh is None else float(thresh)
    return ripser(X, maxdim=maxdim, thresh=T, metric=metric)

def make_landscape(diagram, n_bins=400, k_max=5):
    """
    Self-contained persistence landscape builder (no persim needed).

    Args:
      diagram: np.ndarray of shape (M, 2), birth/death pairs
      n_bins:  number of grid points on the x-axis (ε scale)
      k_max:   number of landscape layers λ_1..λ_k to return

    Returns:
      xs:      (n_bins,) grid
      layers:  (k_max, n_bins) where layers[k-1] = λ_k(xs)
    """
    # handle edge cases
    if diagram is None or len(diagram) == 0:
        xs = np.linspace(0.0, 1.0, n_bins)
        return xs, np.zeros((k_max, n_bins), dtype=float)

    dgm = np.asarray(diagram, dtype=float)
    dgm = dgm[np.isfinite(dgm[:, 1])]
    dgm = dgm[dgm[:, 1] > dgm[:, 0]]  # keep proper intervals
    if len(dgm) == 0:
        xs = np.linspace(0.0, 1.0, n_bins)
        return xs, np.zeros((k_max, n_bins), dtype=float)

    # Build a scale grid based on max death
    xmax = float(np.max(dgm[:, 1]))
    xs = np.linspace(0.0, max(1e-6, xmax), n_bins)

    # For each (b, d), triangle value at x is max(0, min(x-b, d-x))
    # We'll accumulate all triangles into an (n_bins, M) matrix
    B = dgm[:, 0][None, :]  # (1, M)
    D = dgm[:, 1][None, :]  # (1, M)
    X = xs[:, None]         # (n_bins, 1)

    left = X - B            # (n_bins, M)
    right = D - X           # (n_bins, M)
    tri = np.minimum(left, right)
    tri[tri < 0.0] = 0.0    # zero outside [b, d]

    # For each x (row), sort triangle heights descending and pick top k
    tri_sorted = np.sort(tri, axis=1)[:, ::-1]
    k_use = min(k_max, tri_sorted.shape[1])

    layers = np.zeros((k_max, n_bins), dtype=float)
    if k_use > 0:
        layers[:k_use, :] = tri_sorted[:, :k_use].T  # (k_use, n_bins)

    return xs, layers

def landscape_distance(LA, LB, p=2):
    """
    LA, LB: arrays (k, n_bins) on same grid length (we assume same bins here)
    """
    if LA.shape != LB.shape:
        # quick resample LB to LA grid length
        from scipy.interpolate import interp1d
        kA, nA = LA.shape
        kB, nB = LB.shape
        k = min(kA, kB)
        LA = LA[:k]; LB = LB[:k]
        xsA = np.linspace(0, 1, nA)
        xsB = np.linspace(0, 1, nB)
        LB_rs = np.zeros_like(LA)
        for i in range(k):
            f = interp1d(xsB, LB[i], kind='linear', fill_value='extrapolate')
            LB_rs[i] = f(xsA)
        LB = LB_rs
    return np.linalg.norm((LA - LB).ravel(), ord=p)

def save_csv(path, array, header=None):
    arr = np.asarray(array)
    np.savetxt(path, arr, delimiter=",", header=header or "", comments="")

def plot_landscape(xs, layers, title, outpath):
    plt.figure()
    for i, y in enumerate(layers, start=1):
        # TeX-friendly labels (avoid unicode issues in PGF)
        plt.plot(xs, y, label=rf"$\lambda_{i}$")
    plt.xlabel(r"scale ($\varepsilon$)")
    plt.ylabel(r"landscape value")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    savefig_smart(outpath)
    plt.close()

# =========================
# Your CWWAE model (as given)
# =========================
with open(CFG) as f:
    cfg = json.load(f)

class CWWAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H, pose_dim, joint_dim, latent_dim = (
            cfg['hidden_dim'], cfg['pose_dim'], cfg['joint_dim'], cfg['latent_dim']
        )
        self.enc = nn.Sequential(
            nn.Linear(pose_dim + joint_dim, H), nn.ReLU(),
            nn.Linear(H, H), nn.ReLU()
        )
        self.enc_mu   = nn.Linear(H, latent_dim)
        self.enc_logv = nn.Linear(H, latent_dim)

        self.prior_x = nn.Sequential(
            nn.Linear(pose_dim, H//2), nn.ReLU(),
            nn.Linear(H//2, H//2), nn.ReLU(),
            nn.Linear(H//2, latent_dim)
        )

        self.dec = nn.Sequential(
            nn.Linear(latent_dim + pose_dim, H),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(H, H),
            nn.ReLU(),
            nn.Linear(H, joint_dim)
        )

    def prior_mu(self, pose):
        return self.prior_x(pose)

    def decode(self, z, pose):
        return self.dec(torch.cat([z, pose], dim=1))

# =========================
# Conditioning helpers
# =========================
def build_cond_from_pose14_real(pos_scaler, pose14_real):
    """
    pose14_real: [Lpos(0:3), Lquat(3:7), Rpos(7:10), Rquat(10:14)] in 'real' units
    Returns X_cond row (14-d) as used at training time.
    """
    pose14_real = np.asarray(pose14_real, dtype=np.float32)
    pos6_real   = np.r_[pose14_real[0:3], pose14_real[7:10]].reshape(1,6)
    quat8_real  = np.r_[pose14_real[3:7], pose14_real[10:14]].reshape(1,8)
    quat8_real  = normalize_quats_np(quat8_real)
    pos6_scaled = pos_scaler.transform(pos6_real)
    X_cond_row  = stack_pos_quat(pos6_scaled, quat8_real)
    return X_cond_row[0]

def interpolate_pose14(a, b, t):
    """
    Linear interp in R^14 (positions linear; quaternions naive lerp then renorm).
    a, b: pose14_real
    """
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    out = (1.0 - t) * a + t * b
    # re-normalize quats
    for s in (slice(3,7), slice(10,14)):
        q = out[s]
        n = np.linalg.norm(q)
        out[s] = q / max(n, 1e-8)
    return out.astype(np.float32)

# =========================
# Analyses
# =========================
@torch.no_grad()
def sample_latents_prior_mu_noise(model, cond_rows, n_samples, noise_std=0.5, device="cpu"):
    """
    cond_rows: (M, 14) conditioning rows (scaled pos + normalized quats)
               We'll replicate each row to produce n_samples per condition.
    Returns: Z (M * n_samples, latent_dim)
    """
    device = torch.device(device)
    cond = torch.tensor(cond_rows, dtype=torch.float32, device=device)
    if cond.ndim == 1:
        cond = cond[None, :]
    M = cond.shape[0]
    cond_rep = cond.repeat_interleave(n_samples, dim=0)

    mu = model.prior_mu(cond_rep)  # (M*n, latent_dim)
    eps = torch.randn_like(mu)
    z = mu + noise_std * eps
    return z.cpu().numpy()

def analyze_translation(model, pos_scaler, pose_start_real, pose_end_real,
                        steps=15, n_samples=1000, subsample=1500,
                        maxdim=1, k_max=5, n_bins=400, outdir="translation", device="cpu",  noise_std=0.5):
    ensure_dir(outdir)
    L0_list, L1_list = [], []
    D0, D1 = [], []

    # Build path of pose14_real
    poses_real = [interpolate_pose14(pose_start_real, pose_end_real, t) for t in np.linspace(0.0, 1.0, steps)]

    for i, pose_real in enumerate(poses_real):
        Xc_row = build_cond_from_pose14_real(pos_scaler, pose_real)
        # latent sampling around prior mean:
        Z = sample_latents_prior_mu_noise(model, Xc_row, n_samples=n_samples, noise_std=LATENT_NOISE_STD, device=device)
        Z = standardize_points(Z)
        Z = sub_sample(Z, n=subsample)

        res = ripser_diagram(Z, maxdim=maxdim)
        dgms = res["dgms"]  # [H0, H1, ...]
        xs0, L0 = make_landscape(dgms[0], n_bins=n_bins, k_max=k_max)
        L0_list.append((xs0, L0))
        plot_landscape(xs0, L0, f"Translation Pose {i} - H0", os.path.join(outdir, f"trans_pose{i:03d}_H0.png"))

        if maxdim >= 1:
            xs1, L1 = make_landscape(dgms[1], n_bins=n_bins, k_max=k_max)
            L1_list.append((xs1, L1))
            plot_landscape(xs1, L1, f"Translation Pose {i} - H1", os.path.join(outdir, f"trans_pose{i:03d}_H1.png"))
        else:
            L1_list.append(None)

    # Distances between consecutive landscapes
    for i in range(len(L0_list) - 1):
        _, LA0 = L0_list[i]
        _, LB0 = L0_list[i+1]
        D0.append(landscape_distance(LA0, LB0, p=2))

        if L1_list[i] is not None and L1_list[i+1] is not None:
            _, LA1 = L1_list[i]
            _, LB1 = L1_list[i+1]
            D1.append(landscape_distance(LA1, LB1, p=2))
        else:
            D1.append(np.nan)

    D0 = np.asarray(D0); D1 = np.asarray(D1)
    save_csv(os.path.join(outdir, "translation_H0_landscape_distances.csv"), D0, header="d(L_i, L_{i+1}) for H0")
    save_csv(os.path.join(outdir, "translation_H1_landscape_distances.csv"), D1, header="d(L_i, L_{i+1}) for H1")

    # Plot distance series (PNG previews)
    plt.figure(); plt.plot(D0, marker='o'); plt.title("Translation consecutive distances (H0)"); plt.xlabel("step"); plt.ylabel(r"$\lVert \Delta \text{ landscape} \rVert_2$"); plt.tight_layout()
    plt.savefig(os.path.join(outdir, "translation_H0_distance_series.png"), dpi=300); plt.close()

    plt.figure(); plt.plot(D1, marker='o'); plt.title("Translation consecutive distances (H1)"); plt.xlabel("step"); plt.ylabel(r"$\lVert \Delta \text{ landscape} \rVert_2$"); plt.tight_layout()
    plt.savefig(os.path.join(outdir, "translation_H1_distance_series.png"), dpi=300); plt.close()

    return L0_list, L1_list, D0, D1

def analyze_redundancy(model, pos_scaler, pose_fixed_real,
                       n_samples=4000, subsample=2000,
                       maxdim=2, k_max=5, n_bins=400, outdir="redundancy", device="cpu",  noise_std=0.5):
    ensure_dir(outdir)
    Xc_row = build_cond_from_pose14_real(pos_scaler, pose_fixed_real)

    # Sample many latent points for the fixed pose
    Z = sample_latents_prior_mu_noise(model, Xc_row, n_samples=n_samples, noise_std=LATENT_NOISE_STD, device=device)
    Z = standardize_points(Z)
    Z = sub_sample(Z, n=subsample)

    res = ripser_diagram(Z, maxdim=maxdim)
    dgms = res["dgms"]  # [H0, H1, H2...]

    # Save diagrams
    for dim, dgm in enumerate(dgms):
        dgm = dgm[np.isfinite(dgm[:, 1])]
        save_csv(os.path.join(outdir, f"redundancy_dgm_H{dim}.csv"), dgm, header="birth,death")

    xs0, L0 = make_landscape(dgms[0], n_bins=n_bins, k_max=k_max)
    plot_landscape(xs0, L0, "Redundancy (fixed pose) - H0", os.path.join(outdir, "redundancy_H0.pgf"))

    if maxdim >= 1:
        xs1, L1 = make_landscape(dgms[1], n_bins=n_bins, k_max=k_max)
        plot_landscape(xs1, L1, "Redundancy (fixed pose) - H1", os.path.join(outdir, "redundancy_H1.pgf"))
    else:
        xs1, L1 = None, None

    return {"Z": Z, "dgms": dgms, "landscapes": {"H0": (xs0, L0), "H1": (xs1, L1)}}

# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=CKPT)
    ap.add_argument("--cfg",  type=str, default=CFG)
    ap.add_argument("--outdir", type=str, default=OUTDIR)
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    # Translation controls
    ap.add_argument("--do_translation", action="store_true")
    ap.add_argument("--steps", type=int, default=TRANS_STEPS)
    ap.add_argument("--trans_samples", type=int, default=TRANS_SAMPLES_PER)
    ap.add_argument("--trans_subsample", type=int, default=TRANS_SUBSAMPLE)

    # Redundancy controls
    ap.add_argument("--do_redundancy", action="store_true")
    ap.add_argument("--red_samples", type=int, default=RED_SAMPLES)
    ap.add_argument("--red_subsample", type=int, default=RED_SUBSAMPLE)

    # Pose inputs:
    # Option A: use indices from validation set to define start/end/fixed poses
    ap.add_argument("--use_val_indices", action="store_true")
    ap.add_argument("--idx_start", type=int, default=0)
    ap.add_argument("--idx_end",   type=int, default=10)
    ap.add_argument("--idx_fixed", type=int, default=0)

    # Option B: provide explicit pose14_real values (14 floats)
    ap.add_argument("--pose_start14", type=float, nargs=14, default=None)
    ap.add_argument("--pose_end14",   type=float, nargs=14, default=None)
    ap.add_argument("--pose_fixed14", type=float, nargs=14, default=None)

    # PH hyperparams
    ap.add_argument("--maxdim_trans", type=int, default=TRANS_MAX_HOM_DIM)
    ap.add_argument("--maxdim_red",   type=int, default=RED_MAX_HOM_DIM)
    ap.add_argument("--k_max",        type=int, default=TRANS_LANDSCAPE_K)
    ap.add_argument("--n_bins",       type=int, default=TRANS_LANDSCAPE_B)
    ap.add_argument("--latent_noise_std", type=float, default=LATENT_NOISE_STD)

    args = ap.parse_args()

    # Load scalers & validation data (to borrow real poses)
    x_scaler   = joblib.load(os.path.join(DATA, 'x_scaler_fixed.pkl'))
    y_scaler   = joblib.load(os.path.join(DATA, 'y_scaler.pkl'))           # not used here
    pos_scaler = joblib.load(os.path.join(DATA, 'pos_scaler.pkl'))

    X_val_s   = np.load(os.path.join(DATA, 'X_val_scaled_fixed.npy'))
    X_val_real = x_scaler.inverse_transform(X_val_s)  # real units, (N,14)

    # Build model & load weights
    device = torch.device(args.device)
    with open(args.cfg) as f:
        cfg_local = json.load(f)
    model = CWWAE(cfg_local).to(device)
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # strip common prefixes
    state = { (k.replace("module.", "").replace("model.", "")) : v for k, v in state.items() }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:    print("[WARN] Missing keys:", missing[:8], "..." if len(missing)>8 else "")
    if unexpected: print("[WARN] Unexpected keys:", unexpected[:8], "..." if len(unexpected)>8 else "")
    model.eval()

    ensure_dir(args.outdir)

    # Decide poses
    if args.use_val_indices:
        pose_start_real = X_val_real[args.idx_start]
        pose_end_real   = X_val_real[args.idx_end]
        pose_fixed_real = X_val_real[args.idx_fixed]
    else:
        # If explicit ones are given, use them; else fall back to first three from val
        pose_start_real = np.asarray(args.pose_start14, dtype=np.float32) if args.pose_start14 is not None else X_val_real[0]
        pose_end_real   = np.asarray(args.pose_end14,   dtype=np.float32) if args.pose_end14   is not None else X_val_real[10]
        pose_fixed_real = np.asarray(args.pose_fixed14, dtype=np.float32) if args.pose_fixed14 is not None else X_val_real[0]

    # A) Translation
    if args.do_translation:
        out_trans = os.path.join(args.outdir, "translation")
        analyze_translation(
            model=model,
            pos_scaler=pos_scaler,
            pose_start_real=pose_start_real,
            pose_end_real=pose_end_real,
            steps=args.steps,
            n_samples=args.trans_samples,
            subsample=args.trans_subsample,
            maxdim=args.maxdim_trans,
            k_max=args.k_max,
            n_bins=args.n_bins,
            outdir=out_trans,
            device=device,
            noise_std=float(args.latent_noise_std)
        )
        print(f"[OK] Translation analysis saved to: {out_trans}")

    # B) Redundancy
    if args.do_redundancy:
        out_red = os.path.join(args.outdir, "redundancy")
        analyze_redundancy(
            model=model,
            pos_scaler=pos_scaler,
            pose_fixed_real=pose_fixed_real,
            n_samples=args.red_samples,
            subsample=args.red_subsample,
            maxdim=args.maxdim_red,
            k_max=args.k_max,
            n_bins=args.n_bins,
            outdir=out_red,
            device=device,
            noise_std=float(args.latent_noise_std)
        )
        print(f"[OK] Redundancy analysis saved to: {out_red}")

    if not args.do_translation and not args.do_redundancy:
        print("[WARN] Nothing to do. Pass --do_translation and/or --do_redundancy.")

if __name__ == "__main__":
    main()
