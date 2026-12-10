import os
import h5py
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

def normalize_quaternions(q):
    """Normalize quaternion vectors along the last axis."""
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / norm

def load_data_and_scalers(directory, filepath):
    # Load the raw HDF5 data
    with h5py.File(filepath, 'r') as file:
        joint_positions = file['joint_positions'][:]
        target_poses = file['target_poses'][:]  # shape (N, 2, 7)

    # Normalize quaternions for both right and left arm
    target_poses[:, 0, 3:7] = normalize_quaternions(target_poses[:, 0, 3:7])
    target_poses[:, 1, 3:7] = normalize_quaternions(target_poses[:, 1, 3:7])

    # Flatten target poses into (N, 14) vector: [pose_R (7), pose_L (7)]
    target_poses = target_poses.reshape(target_poses.shape[0], -1)  # (N, 14)

    # Split into train/val/test
    X_train, X_test, y_train, y_test = train_test_split(target_poses, joint_positions, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42)

    # Scale with MinMaxScaler (-1, 1)
    x_scaler = MinMaxScaler(feature_range=(-1, 1))
    y_scaler = MinMaxScaler(feature_range=(-1, 1))

    X_train = x_scaler.fit_transform(X_train)
    X_val = x_scaler.transform(X_val)
    X_test = x_scaler.transform(X_test)

    y_train = y_scaler.fit_transform(y_train)
    y_val = y_scaler.transform(y_val)
    y_test = y_scaler.transform(y_test)

   
    os.makedirs(directory, exist_ok=True)

    # Save preprocessed data
    np.save(os.path.join(directory, 'X_train_scaled.npy'), X_train)
    np.save(os.path.join(directory, 'X_val_scaled.npy'), X_val)
    np.save(os.path.join(directory, 'X_test_scaled.npy'), X_test)
    np.save(os.path.join(directory, 'y_train_scaled.npy'), y_train)
    np.save(os.path.join(directory, 'y_val_scaled.npy'), y_val)
    np.save(os.path.join(directory, 'y_test_scaled.npy'), y_test)

    # Save scalers
    joblib.dump(x_scaler, os.path.join(directory, 'x_scaler.pkl'))
    joblib.dump(y_scaler, os.path.join(directory, 'y_scaler.pkl'))

    print("✅ Data, splits, and scalers saved to:", directory)

# === Run Preprocessing ===
if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, 'processed')
    data_file = os.path.join(base_dir, 'data_rtb_quat.hdf5')

    load_data_and_scalers(output_dir, data_file)
