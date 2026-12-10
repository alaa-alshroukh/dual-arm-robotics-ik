# Dual-Arm Robot Inverse Kinematics

**Generative Deep Learning with CVAE and WAE-MMD**

<p align="center">
  <img src="dualarm_robot_hd.png" width="600" alt="Dual-Arm Robot">
</p>

## Project Overview

This research project investigates generative deep learning approaches for solving inverse kinematics (IK) in redundant dual-arm robotic systems with 14 degrees of freedom (DoF).

The objective is to learn the one-to-many mapping between desired end-effector poses and feasible joint configurations using conditional generative neural networks.

Unlike deterministic approaches, generative models aim to capture multiple possible joint configurations corresponding to the same target pose.

Developed during a research internship at **Chemnitz University of Technology, Germany**.

## Project Highlights

- Dual-arm robotic system with 14 degrees of freedom
- Synthetic dataset containing 100,000 robotic configurations
- Implementation and evaluation of conditional generative models
- Hyperparameter configuration and model experimentation
- Forward kinematics-based performance evaluation
- Latent space and topological data analysis
- 63.1% reduction in mean position error under the model comparison protocol

## Technologies

- **Programming:** Python
- **Deep Learning:** PyTorch
- **Generative Models:** CVAE, WAE-MMD
- **Robotics:** PyBullet, URDF, Forward and Inverse Kinematics
- **Data Processing:** NumPy, Pandas
- **Optimization:** Saved hyperparameter configurations
- **Visualization:** Matplotlib, UMAP, t-SNE
- **Analysis:** Topological Data Analysis (TDA)

## Problem Formulation

The inverse kinematics problem is formulated as a conditional generative learning task.

**Input:**

- Right end-effector position and orientation
- Left end-effector position and orientation
- Total input dimensions: 14

**Output:**

- Seven joint angles for the right robotic arm
- Seven joint angles for the left robotic arm
- Total output dimensions: 14

The generative approach addresses the redundancy of the robotic system, where multiple joint configurations can correspond to the same end-effector poses.

## Dataset

The experimental dataset consists of 100,000 synthetic robotic configurations.

| Parameter | Value |
|---|---:|
| Total configurations | 100,000 |
| Degrees of freedom | 14 |
| Input dimensions | 14 |
| Output dimensions | 14 |
| Training samples | 60,000 |
| Validation samples | 20,000 |
| Test samples | 20,000 |

Each sample contains joint configurations and corresponding end-effector positions and orientations.

## Methodology

1. Synthetic robotic dataset generation
2. Data preprocessing
3. Conditional generative model development
4. Neural network training
5. Hyperparameter optimization
6. Forward kinematics-based evaluation
7. Latent space analysis
8. Decoder-only sampling and evaluation

## Model Architectures

### Conditional Variational Autoencoder (CVAE)

The CVAE learns a conditional latent representation of joint configurations associated with desired end-effector poses.

The decoder generates joint configurations conditioned on the target poses and latent variables.

### CVAE with WAE-MMD

This approach incorporates Maximum Mean Discrepancy (MMD) regularization to improve the alignment of the latent distribution with the prior distribution.

The objective is to improve the quality of the learned latent representation and generated robotic configurations.

## Robot Simulation

The following animation illustrates trajectory interpolation in the dual-arm robotic system.

<p align="center">
  <img src="interpolation_trajectory.gif" width="550" alt="Robot Trajectory Interpolation">
</p>

## Experimental Results

### Model Comparison

Evaluation on 20,000 samples.

| Model | Mean Position Error (m) | Mean Rotation Error (rad) |
|---|---:|---:|
| CVAE | 0.06985 | 0.19567 |
| CVAE + WAE-MMD | **0.02574** | **0.07052** |

Under this evaluation protocol, the CVAE + WAE-MMD model achieved:

- **63.1% reduction in mean position error**
- **64.0% reduction in mean rotation error**
- Mean position error of approximately **2.57 cm**

### Decoder-Only Evaluation

Best-of-32 sampling on 20,000 samples.

| Model | Mean Position Error (m) | Mean Rotation Error (rad) |
|---|---:|---:|
| CVAE | 0.42138 | 1.10967 |
| C(W)AE | 0.47267 | 1.12712 |

The decoder-only results highlight remaining challenges in independent inverse kinematics generation and latent prior sampling.

These are archived experimental results. The exact model-comparison protocol and checkpoint provenance have not been independently established. The two tables must not be interpreted as equivalent measures of independent IK performance. Current evaluation scripts use conditional-prior means, not best-of-32 sampling, and fit orientation calibration on validation predictions only. No new metrics were generated during repository cleanup.

### Detailed Results

- [Model Comparison](model_comparison.csv)
- [Decoder-Only Evaluation](model_comparison_decoder_only.csv)

## Latent Space Analysis

The project investigates the structure of learned latent representations using dimensionality reduction and topological analysis.

<p align="center">
  <img src="latent_space_umap_tsne.png" width="700" alt="Latent Space Analysis">
</p>

### Topological Data Analysis

Persistent homology and topological analysis were explored to investigate the structure of the learned latent spaces.

<p align="center">
  <img src="latent_rips_and_persistence_cvae_val.png" width="650" alt="CVAE Topological Analysis">
</p>

<p align="center">
  <img src="latent_rips_and_persistence_cwwae_val.png" width="650" alt="CWAE Topological Analysis">
</p>

### Trajectory Interpolation

<p align="center">
  <img src="interpolation_trajectory.png" width="650" alt="Trajectory Interpolation Results">
</p>

## Repository Structure

| File or Folder | Description |
|---|---|
| train_cvae.py | CVAE model training |
| train_cwae.py | Conditional WAE model training |
| evaluate_cvae.py | CVAE model evaluation |
| evaluate_cwae.py | CWAE model evaluation |
| dualarm.py | Dual-arm robotics utilities |
| process_data.py | Dataset preprocessing |
| consistency_correction.py | Consistency correction |
| latent_topology.py | Topological data analysis |
| latent_cvae.py | CVAE latent space analysis |
| latent_cwae.py | CWAE latent space analysis |
| robot_illustration.py | Robot illustration |
| visualise.py | Visualization utilities |
| best_config_7.json | Model configuration |
| best_config_11.json | Model configuration |
| models/ | Additional model configurations |
| meshes/ | Robot geometry |
| dualarm_hands.urdf | Robot description |
| requirements.txt | Python dependencies |

## Installation and Dependencies

Research archive; not an end-to-end verified release. Python 3.10 is a suggested starting environment, not a tested compatibility guarantee. Git and a C/C++ build toolchain may be needed for Robotics Toolbox.

```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate; Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

For `dualarm.py`, also install `requirements-robotics.txt`. Its additional package versions are not verified. Install only trusted dependencies and use trusted local checkpoint and scaler files.

### Research workflow

1. Place the authorized original `data_rtb_quat.hdf5` in the repository root.
2. Run `python process_data.py` to create the 60/20/20 splits and scalers.
3. Run `python consistency_correction.py` to generate corrected pose arrays and the fixed scaler. Check joint ordering, units and frame conventions against the original data.
4. Run `python train_cvae.py` or `python train_cwae.py` to train and save artifacts in `checkpoints/`. Training creates the position scaler when needed.
5. Run `python evaluate_cvae.py` or `python evaluate_cwae.py` with matching trained checkpoints, configs and scalers. Evaluation reports degrees for rotation; archived CSVs use radians.

The visualization and latent-analysis scripts are research utilities and may require matching historical model architectures or additional setup (including LaTeX for PGF output). Dataset and checkpoint files are not included. The archived results have not been reproduced from this snapshot.

See [Publication and reproducibility notes](REVIEW_NOTES.md) before sharing.

## Key Contributions

- Development of conditional generative models for robotic inverse kinematics
- Synthetic dataset generation and preprocessing
- Neural network training and hyperparameter optimization
- Quantitative evaluation of position and orientation errors
- Analysis of latent representations
- Investigation of decoder-only inference limitations
- Robot simulation and trajectory visualization

## Future Work

- Improve decoder-only inference accuracy
- Optimize conditional latent prior distributions
- Improve generalization to unseen target poses
- Integrate collision-aware inverse kinematics
- Investigate real-time inference performance
- Evaluate deployment on physical robotic systems

## Author

**Alaa Alshroukh**

M.Sc. Neurorobotics | B.Sc. Mechatronics

Chemnitz University of Technology, Germany

Research interests:

Artificial Intelligence | Machine Learning | Generative AI | Robot Learning | Robotics

[GitHub Profile](https://github.com/alaa-alshroukh)
