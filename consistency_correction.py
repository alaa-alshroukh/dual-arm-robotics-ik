
import os
import json
import numpy as np
import joblib
from tqdm import tqdm
from roboticstoolbox import ERobot

# --------- Paths ---------
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, 'processed')

# original files (as you currently have)
X_train_scaled_path = os.path.join(data_dir, 'X_train_scaled.npy')
X_val_scaled_path   = os.path.join(data_dir, 'X_val_scaled.npy')
X_test_scaled_path  = os.path.join(data_dir, 'X_test_scaled.npy')  # if exists

y_train_scaled_path = os.path.join(data_dir, 'y_train_scaled.npy')
y_val_scaled_path   = os.path.join(data_dir, 'y_val_scaled.npy')
y_test_scaled_path  = os.path.join(data_dir, 'y_test_scaled.npy')  # if exists

x_scaler_path = os.path.join(data_dir, 'x_scaler.pkl')
y_scaler_path = os.path.join(data_dir, 'y_scaler.pkl')

# outputs (fixed)
X_train_scaled_fixed_path = os.path.join(data_dir, 'X_train_scaled_fixed.npy')
X_val_scaled_fixed_path   = os.path.join(data_dir, 'X_val_scaled_fixed.npy')
X_test_scaled_fixed_path  = os.path.join(data_dir, 'X_test_scaled_fixed.npy')

x_scaler_fixed_path = os.path.join(data_dir, 'x_scaler_fixed.pkl')
mapping_info_json   = os.path.join(data_dir, 'joint_mapping_used.json')

# URDF
urdf_path = os.path.join(base_dir, 'dualarm_hands.urdf')
LEFT_END  = 'left_lbr_iiwa_link_7'
RIGHT_END = 'right_lbr_iiwa_link_7'

# --------- Load scalers + data ---------
print('Loading scalers and data...')
x_scaler = joblib.load(x_scaler_path)
y_scaler = joblib.load(y_scaler_path)

X_train_scaled = np.load(X_train_scaled_path)
X_val_scaled   = np.load(X_val_scaled_path)
X_test_scaled  = np.load(X_test_scaled_path) if os.path.exists(X_test_scaled_path) else None

y_train_scaled = np.load(y_train_scaled_path)
y_val_scaled   = np.load(y_val_scaled_path)
y_test_scaled  = np.load(y_test_scaled_path) if os.path.exists(y_test_scaled_path) else None

# inverse-transform joints to "real" units per your y_scaler
y_train_real = y_scaler.inverse_transform(y_train_scaled)
y_val_real   = y_scaler.inverse_transform(y_val_scaled)
y_test_real  = y_scaler.inverse_transform(y_test_scaled) if y_test_scaled is not None else None


SWAP_LR = False  

def maybe_swap_lr(q):
    # q shape (..., 14) -> swap first 7 with last 7
    if not SWAP_LR:
        return q
    q = q.copy()
    q[..., :7], q[..., 7:] = q[..., 7:].copy(), q[..., :7].copy()
    return q

# If some axes are inverted (e.g., mirrored mount), flip signs here.
# Provide a per-joint multiplier of +1 or -1 for 14 joints.
SIGN = np.ones(14, dtype=float)


def apply_sign(q):
    return q * SIGN

def auto_deg_to_rad(q):
    if np.nanmax(np.abs(q)) > 3*np.pi:  # ~9.42
        print('🔁 Detected large joint magnitudes; applying degrees → radians.')
        return np.deg2rad(q)
    return q

# --------- URDF FK helpers ---------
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
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q[3] = (R[2, 1] - R[1, 2]) / s
            q[0] = 0.25 * s
            q[1] = (R[0, 1] + R[1, 0]) / s
            q[2] = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q[3] = (R[0, 2] - R[2, 0]) / s
            q[0] = (R[0, 1] + R[1, 0]) / s
            q[1] = 0.25 * s
            q[2] = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q[3] = (R[1, 0] - R[0, 1]) / s
            q[0] = (R[0, 2] + R[2, 0]) / s
            q[1] = (R[1, 2] + R[2, 1]) / s
            q[2] = 0.25 * s
    q /= np.linalg.norm(q) + 1e-12
    return q  # [x,y,z,w]

def urdf_pose_real(robot, q_real, left_link, right_link):
    robot.q = q_real
    LT = robot.fkine(robot.q, end=left_link.name).A
    RT = robot.fkine(robot.q, end=right_link.name).A
    left_pose  = np.concatenate([LT[:3, 3], matrix_to_quaternion(LT)])
    right_pose = np.concatenate([RT[:3, 3], matrix_to_quaternion(RT)])
    return np.concatenate([left_pose, right_pose])  # shape (14,)

# --------- Load URDF ---------
print('Loading URDF...')
robot = ERobot.URDF(urdf_path)
left_link  = robot.link_dict[LEFT_END]
right_link = robot.link_dict[RIGHT_END]

# --------- Apply mapping (swap/sign/units) ----------
def map_joints(q_real):
    q_mapped = maybe_swap_lr(q_real)
    q_mapped = apply_sign(q_mapped)
    q_mapped = auto_deg_to_rad(q_mapped)
    return q_mapped

# --------- Regenerate X from URDF ----------
def regenerate_X_from_urdf(y_real):
    X_real_list = []
    for i in tqdm(range(y_real.shape[0]), desc='FK (URDF)'):
        q = map_joints(y_real[i])
        pose_real = urdf_pose_real(robot, q, left_link, right_link)
        X_real_list.append(pose_real)
    X_real = np.stack(X_real_list, axis=0)  # (N,14), real units
    return X_real

print('Regenerating train poses from URDF...')
X_train_real_fk = regenerate_X_from_urdf(y_train_real)
print('Regenerating val poses from URDF...')
X_val_real_fk   = regenerate_X_from_urdf(y_val_real)
X_test_real_fk  = None
if y_test_real is not None:
    print('Regenerating test poses from URDF...')
    X_test_real_fk = regenerate_X_from_urdf(y_test_real)

# --------- Fit new x_scaler on URDF poses and rescale ----------
from sklearn.preprocessing import StandardScaler
x_scaler_fixed = StandardScaler()
x_scaler_fixed.fit(X_train_real_fk)

X_train_scaled_fixed = x_scaler_fixed.transform(X_train_real_fk)
X_val_scaled_fixed   = x_scaler_fixed.transform(X_val_real_fk)
X_test_scaled_fixed  = x_scaler_fixed.transform(X_test_real_fk) if X_test_real_fk is not None else None

# --------- Save corrected arrays + scaler ----------
np.save(X_train_scaled_fixed_path, X_train_scaled_fixed)
np.save(X_val_scaled_fixed_path,   X_val_scaled_fixed)
if X_test_scaled_fixed is not None:
    np.save(X_test_scaled_fixed_path, X_test_scaled_fixed)

joblib.dump(x_scaler_fixed, x_scaler_fixed_path)

# Save mapping info for reproducibility
mapping_info = {
    "SWAP_LR": bool(SWAP_LR),
    "SIGN": SIGN.tolist(),
    "auto_degree_to_radian_applied": bool(np.nanmax(np.abs(map_joints(y_train_real[:1000]))) > 3.2)
}
with open(mapping_info_json, 'w') as f:
    json.dump(mapping_info, f, indent=2)

# --------- Report before/after sanity ---------
def sanity_pos_error(X_scaled_old, y_real):
    # compare old X (inverse scaled) to URDF FK(y_real mapped)
    X_old_real = x_scaler.inverse_transform(X_scaled_old)
    idx = np.random.permutation(len(y_real))[:min(2000, len(y_real))]
    errs = []
    for i in idx:
        pose_urdf = urdf_pose_real(robot, map_joints(y_real[i]), left_link, right_link)
        pose_old  = X_old_real[i]
        eL = np.linalg.norm(pose_urdf[:3]   - pose_old[:3])
        eR = np.linalg.norm(pose_urdf[7:10] - pose_old[7:10])
        errs.append(0.5*(eL+eR))
    return float(np.mean(errs))

def sanity_pos_error_new(X_scaled_new, y_real):
    # X_scaled_new is from URDF FK + x_scaler_fixed
    # inverse -> real should be identical to URDF pose (small numerical noise)
    X_new_real = x_scaler_fixed.inverse_transform(X_scaled_new)
    idx = np.random.permutation(len(y_real))[:min(2000, len(y_real))]
    errs = []
    for i in idx:
        pose_urdf = urdf_pose_real(robot, map_joints(y_real[i]), left_link, right_link)
        pose_new  = X_new_real[i]
        eL = np.linalg.norm(pose_urdf[:3]   - pose_new[:3])
        eR = np.linalg.norm(pose_urdf[7:10] - pose_new[7:10])
        errs.append(0.5*(eL+eR))
    return float(np.mean(errs))

before = sanity_pos_error(X_train_scaled, y_train_real)
after  = sanity_pos_error_new(X_train_scaled_fixed, y_train_real)

print(f"🔎 Old dataset sanity (GT joints through URDF vs OLD X): {before:.4f} m")
print(f"✅ New dataset sanity (URDF FK vs NEW X): {after:.6f} m (should be ~0)")
print("Saved:")
print("  -", X_train_scaled_fixed_path)
print("  -", X_val_scaled_fixed_path)
if X_test_scaled is not None:
    print("  -", X_test_scaled_fixed_path)
print("  -", x_scaler_fixed_path)
print("  -", mapping_info_json)
