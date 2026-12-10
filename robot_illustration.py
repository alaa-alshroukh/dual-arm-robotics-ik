import pybullet as p
import pybullet_data
import os
from PIL import Image  # for saving as PNG

# Connect in DIRECT mode if you only want offscreen rendering (no GUI window)
p.connect(p.DIRECT)

# Optional: load PyBullet's data path for ground plane, etc.
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load your robot URDF
urdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dualarm_hands.urdf")
robot = p.loadURDF(urdf_path, useFixedBase=True)

# Set camera parameters
width, height = 1920, 1080
fov = 60
aspect = width / height
near, far = 0.1, 5.0

# Position camera
# Better: pull camera back
view_matrix = p.computeViewMatrix(
    cameraEyePosition=[3.0, 0.0, 1.2],  # further away & higher
    cameraTargetPosition=[0, 0, 0.5],
    cameraUpVector=[0, 0, 1],
)
projection_matrix = p.computeProjectionMatrixFOV(
    fov=fov, aspect=aspect, nearVal=near, farVal=far
)

# Render high-res image
img = p.getCameraImage(
    width, height,
    viewMatrix=view_matrix,
    projectionMatrix=projection_matrix,
    renderer=p.ER_BULLET_HARDWARE_OPENGL  # or ER_TINY_RENDERER
)

# Extract RGB image
rgb_array = img[2]  # index 2 = color data
rgb_array = rgb_array[:, :, :3]  # drop alpha channel

# Save with PIL
outpath = "dualarm_robot_hd.png"
Image.fromarray(rgb_array).save(outpath)
print(f"[OK] Saved high-res robot illustration to {outpath}")

# Disconnect when done
p.disconnect()
