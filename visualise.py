import os
import time
import json
import torch
import joblib
import pybullet as p
import pybullet_data
import numpy as np
import torch.nn as nn
import math

# ----------------------------
# CVAE model definition
# ----------------------------
class CVAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(config['pose_dim'] + config['joint_dim'], config['hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['hidden_dim'], config['hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['hidden_dim'], config['latent_dim'] * 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(config['latent_dim'] + config['pose_dim'], config['hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['hidden_dim'], config['hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['hidden_dim'], config['joint_dim'])
        )
        self.latent_dim = config['latent_dim']

    def encode(self, pose, joint):
        x = torch.cat([pose, joint], dim=1)
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        return mu, logvar

    def decode(self, z, pose):
        return self.decoder(torch.cat([z, pose], dim=1))

    def forward(self, pose, joint):
        mu, logvar = self.encode(pose, joint)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z, pose)

# ----------------------------
# PyBullet drawing utilities
# ----------------------------
def draw_sphere(position, color, radius=0.06):
    visual_shape_id = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color)
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual_shape_id, basePosition=position)

def draw_line(start, end, color, width=2):
    return p.addUserDebugLine(start, end, lineColorRGB=color[:3], lineWidth=width)

def draw_frame_rgb(origin_xyz, quat_xyzw, axis_len=0.28, line_width=15):
    """Draw an RGB orientation frame (x=red, y=green, z=blue) at origin with quat (x,y,z,w)."""
    R = p.getMatrixFromQuaternion(quat_xyzw)  # row-major 3x3 flattened
    x_axis = [R[0], R[3], R[6]]
    y_axis = [R[1], R[4], R[7]]
    z_axis = [R[2], R[5], R[8]]
    ox, oy, oz = origin_xyz

    def tip(axis):
        return [ox + axis_len*axis[0], oy + axis_len*axis[1], oz + axis_len*axis[2]]

    ids = []
    ids.append(p.addUserDebugLine([ox, oy, oz], tip(x_axis), [1, 0, 0], lineWidth=line_width))
    ids.append(p.addUserDebugLine([ox, oy, oz], tip(y_axis), [0, 1, 0], lineWidth=line_width))
    ids.append(p.addUserDebugLine([ox, oy, oz], tip(z_axis), [0, 0, 1], lineWidth=line_width))
    return ids

# ----------------------------
# Visualizer (multi-sample, K solutions/sample) with optional MP4 recording
# ----------------------------
def _unit(v):
    n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    return (v[0]/n, v[1]/n, v[2]/n) if n > 1e-12 else (0.0, 0.0, 1.0)

def draw_cylinder_between(a, b, rgba=(1, 0, 0, 0.85), radius=0.03):
    """
    Draw a world-space cylinder from point a to b.
    Thickness is 'radius' (meters), color/alpha via rgba.
    Returns a PyBullet body id (remove with p.removeBody).
    """
    ax, ay, az = a
    bx, by, bz = b
    vx, vy, vz = (bx-ax, by-ay, bz-az)
    L = math.sqrt(vx*vx + vy*vy + vz*vz)
    if L < 1e-9:
        return None  # points coincide

    # Midpoint position
    mid = ((ax+bx)/2.0, (ay+by)/2.0, (az+bz)/2.0)

    # Orientation: rotate cylinder local +Z to vector v
    vhat = _unit((vx, vy, vz))
    # axis = z x vhat
    axx, axy, axz = (-vhat[1], vhat[0], 0.0)
    s = math.sqrt(axx*axx + axy*axy + axz*axz)
    c = vhat[2]  # dot([0,0,1], vhat)

    if s < 1e-12:
        # v parallel to +Z or -Z
        if c > 0:  # already aligned
            orn = (0, 0, 0, 1)
        else:      # 180° about X
            orn = p.getQuaternionFromEuler((math.pi, 0, 0))
    else:
        axx, axy, axz = (axx/s, axy/s, axz/s)
        angle = math.atan2(s, c)
        orn = p.getQuaternionFromAxisAngle((axx, axy, axz), angle)

    vis = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER,
        radius=radius,
        length=L,
        rgbaColor=rgba
    )
    body = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=vis,
        basePosition=mid,
        baseOrientation=orn
    )
    return body


# --- your function, unchanged except for the two red "lines" -> cylinders ---
def visualize_many_samples_many_solutions(
    joint_solutions_list,    # list of arrays, each (K, dof)
    q_true_list,             # list of arrays, each (dof,)
    urdf_path,
    ee_links=(18, 10),
    settle_time=1.0,
    record_path=None
):
    def clear_all_debug():
        p.removeAllUserDebugItems()

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    robot_id = p.loadURDF(urdf_path, useFixedBase=True)
    p.setGravity(0, 0, -10)
    p.resetDebugVisualizerCamera(4, 90, -30, [0.5, 0, 0.5])
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

    log_id = None
    if record_path:
        # Ensure folder exists if a path like "videos/..." is given
        os.makedirs(os.path.dirname(record_path) or ".", exist_ok=True)
        log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, record_path)

    LEFT_EE_LINK, RIGHT_EE_LINK = ee_links
    BASE_POSITION = [0, 0, 0]

    for s_idx, (joint_solutions, q_true) in enumerate(zip(joint_solutions_list, q_true_list)):
        # Make sure nothing from previous sample remains
        clear_all_debug()

        dof = len(q_true)

        # ----- Draw fixed target (actual) pose for THIS sample -----
        for j in range(dof):
            p.resetJointState(robot_id, j, float(q_true[j]))
        left_actual_pos,  left_actual_orn  = p.getLinkState(robot_id, LEFT_EE_LINK)[4:6]
        right_actual_pos, right_actual_orn = p.getLinkState(robot_id, RIGHT_EE_LINK)[4:6]

        # Keep target visuals during all K candidates of this sample
        target_bodies = []
        target_debug = []
        target_bodies.append(draw_sphere(left_actual_pos,  [1, 0, 0, 0.6], radius=0.06))
        target_bodies.append(draw_sphere(right_actual_pos, [1, 0, 0, 0.6], radius=0.06))

        # --- CHANGED: use cylinders instead of debug lines for visibility ---
        rod_left  = draw_cylinder_between(BASE_POSITION, left_actual_pos,  rgba=(1, 0, 0, 0.85), radius=0.03)
        rod_right = draw_cylinder_between(BASE_POSITION, right_actual_pos, rgba=(1, 0, 0, 0.85), radius=0.03)
        target_bodies.extend([rod_left, rod_right])

        # Actual RGB frames (unchanged)
        target_debug += draw_frame_rgb(left_actual_pos,  left_actual_orn,  axis_len=0.35, line_width=7)
        target_debug += draw_frame_rgb(right_actual_pos, right_actual_orn, axis_len=0.35, line_width=7)

        # ----- Iterate over K candidate solutions (predicted) -----
        for k, q_pred in enumerate(joint_solutions):
            for j in range(dof):
                p.resetJointState(robot_id, j, float(q_pred[j]))

            left_pred_pos,  left_pred_orn  = p.getLinkState(robot_id, LEFT_EE_LINK)[4:6]
            right_pred_pos, right_pred_orn = p.getLinkState(robot_id, RIGHT_EE_LINK)[4:6]

            pred_offset = [0, 0, 0.03]
            addv = lambda a, b: [a[0] + b[0], a[1] + b[1], a[2] + b[2]]

            # Separate lists for proper cleanup each candidate
            candidate_bodies = []
            candidate_debug  = []

            # Predicted EE markers (no blue base lines)
            candidate_bodies.append(draw_sphere(left_pred_pos,  [0, 0, 1, 1], radius=0.06))
            candidate_bodies.append(draw_sphere(right_pred_pos, [0, 0, 1, 1], radius=0.06))
            # Predicted frames only
            candidate_debug += draw_frame_rgb(addv(left_pred_pos,  pred_offset), left_pred_orn,  axis_len=0.35, line_width=6)
            candidate_debug += draw_frame_rgb(addv(right_pred_pos, pred_offset), right_pred_orn, axis_len=0.35, line_width=6)

            p.stepSimulation()
            p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
            time.sleep(settle_time)

            # Clean candidate visuals before showing the next one
            for b in candidate_bodies:
                p.removeBody(b)
            for d in candidate_debug:
                p.removeUserDebugItem(d)

        # Cleanup target visuals for this sample
        for b in target_bodies:
            if b is not None:
                p.removeBody(b)
        for d in target_debug:
            p.removeUserDebugItem(d)

        # Safety: clear any lingering debug before next sample
        clear_all_debug()
        p.stepSimulation()
        p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
        time.sleep(0.4)

    if log_id is not None:
        p.stopStateLogging(log_id)
    clear_all_debug()
    p.disconnect()
# ----------------------------
# Main logic
# ----------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths (adjust to your environment)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'processed')
    model_path = os.path.join(base_dir, 'checkpoints', 'trained_cvae_7_best.pth')
    config_path = os.path.join(base_dir, 'best_config_7.json')
    urdf_path = os.path.join(base_dir, 'dualarm_hands.urdf')

    # How many samples and solutions
    N_SAMPLES = 10   # show first 10 samples
    K = 5            # 5 solutions per sample
    record_path = None  # e.g., "videos/ik_multi_10x5.mp4" or None to disable

    # Load config & model
    with open(config_path, 'r') as f:
        config = json.load(f)
    config['device'] = str(device)

    # Load scalers and data
    x_scaler = joblib.load(os.path.join(data_dir, 'x_scaler.pkl'))
    y_scaler = joblib.load(os.path.join(data_dir, 'y_scaler.pkl'))
    X_test_scaled = np.load(os.path.join(data_dir, 'X_test_scaled.npy'))
    Y_test_scaled = np.load(os.path.join(data_dir, 'y_test_scaled.npy'))

    # Convert to tensors
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    Y_test_tensor = torch.tensor(Y_test_scaled, dtype=torch.float32).to(device)

    # Load CVAE
    model = CVAE(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Prepare per-sample K solutions
    total = min(N_SAMPLES, X_test_tensor.size(0))
    joint_solutions_list = []
    q_true_list = []

    with torch.no_grad():
        for idx in range(total):
            pose_1x = X_test_tensor[idx:idx+1]        # (1, pose_dim)
            joint_true_1x = Y_test_tensor[idx:idx+1]  # (1, dof)

            # Posterior sampling for diversity: z ~ N(mu, sigma^2)
            mu, logvar = model.encode(pose_1x, joint_true_1x)
            std = torch.exp(0.5 * logvar)
            z_samples = mu + std * torch.randn(K, mu.size(1), device=device)

            pose_Kx = pose_1x.repeat(K, 1)
            decoded_Kx = model.decode(z_samples, pose_Kx)  # (K, dof)

            # Inverse-scale
            joint_solutions = y_scaler.inverse_transform(decoded_Kx.cpu().numpy())   # (K, dof)
            q_true = y_scaler.inverse_transform(joint_true_1x.cpu().numpy())[0]      # (dof,)

            joint_solutions_list.append(joint_solutions)
            q_true_list.append(q_true)

    # Visualize (and optionally record)
    visualize_many_samples_many_solutions(
        joint_solutions_list=joint_solutions_list,
        q_true_list=q_true_list,
        urdf_path=urdf_path,
        ee_links=(18, 10),
        settle_time=1.0,
        record_path=record_path
    )

if __name__ == '__main__':
    main()

