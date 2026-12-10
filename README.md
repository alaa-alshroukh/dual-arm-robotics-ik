# \# Generative Deep Learning for Dual-Arm Robot Inverse Kinematics

# 

# !\[Dual-Arm Robot](dualarm\_robot\_hd.png)

# 

# \## Project Overview

# 

# This research project investigates generative deep learning

# approaches for solving inverse kinematics (IK) in redundant

# dual-arm robotic systems with 14 degrees of freedom (DoF).

# 

# The objective is to learn the one-to-many mapping between

# desired end-effector poses and feasible joint configurations

# using conditional generative neural networks.

# 

# Developed during a research internship at Chemnitz

# University of Technology.

# 

# \## Technologies

# 

# \- Python

# \- PyTorch

# \- PyBullet

# \- NumPy

# \- Pandas

# \- Matplotlib

# \- Optuna

# \- Conditional Variational Autoencoders (CVAE)

# \- Wasserstein Autoencoders (WAE-MMD)

# \- Forward and Inverse Kinematics

# \- Topological Data Analysis (TDA)

# 

# \## Methodology

# 

# \- Synthetic robotic dataset generation

# \- Conditional generative model development

# \- Neural network training and hyperparameter optimization

# \- Forward kinematics-based evaluation

# \- Position and orientation error analysis

# \- Latent space visualization

# \- Decoder-only sampling and evaluation

# 

# \## Dataset

# 

# The experimental dataset consists of 100,000 robotic

# configurations.

# 

# \- Input: Two end-effector poses (14 dimensions)

# \- Output: Joint configurations (14 dimensions)

# \- Training samples: 60,000

# \- Validation samples: 20,000

# \- Test samples: 20,000

# 

# \## Robot Simulation

# 

# !\[Trajectory Interpolation](interpolation\_trajectory.gif)

# 

# \## Experimental Results

# 

# \### Model Comparison

# 

# Evaluation on 20,000 samples:

# 

# | Model | Position Error (m) | Rotation Error (rad) |

# |---|---:|---:|

# | CVAE | 0.06985 | 0.19567 |

# | CVAE + WAE-MMD | 0.02574 | 0.07052 |

# 

# Under this evaluation protocol, the CVAE + WAE-MMD

# model achieved approximately:

# 

# \- 63.1% reduction in mean position error

# \- 64.0% reduction in mean rotation error

# 

# \### Decoder-Only Evaluation

# 

# Best-of-32 sampling on 20,000 samples:

# 

# | Model | Position Error (m) | Rotation Error (rad) |

# |---|---:|---:|

# | CVAE | 0.42138 | 1.09674 |

# | C(W)AE | 0.47267 | 1.12712 |

# 

# The decoder-only results highlight the remaining

# challenges in independent inverse kinematics generation

# and latent prior sampling.

# 

# Detailed results are available in the CSV files.

# 

# \## Latent Space Analysis

# 

# !\[Latent Space](latent\_space\_umap\_tsne.png)

# 

# The project also investigates latent space representations

# using dimensionality reduction and topological analysis.

# 

# \## Repository Structure

# 

# \- train\_cvae.py: CVAE model training

# \- train\_cwae.py: Conditional WAE model training

# \- evaluate\_cvae.py: CVAE evaluation

# \- evaluate\_cwae.py: CWAE evaluation

# \- dualarm.py: Dual-arm robotics utilities

# \- process\_data.py: Dataset preprocessing

# \- latent\_topology.py: Topological analysis

# \- latent\_cvae.py: CVAE latent space analysis

# \- latent\_cwae.py: CWAE latent space analysis

# \- visualise.py: Visualization

# \- requirements.txt: Python dependencies

# \- models/: Model configurations

# \- meshes/: Robot geometry

# \- dualarm\_hands.urdf: Robot description

# 

# \## Installation

# 

# The project uses Python and PyTorch.

# 

# Dependencies are listed in requirements.txt.

# 

# Dataset files and trained model checkpoints are not

# included in this repository. Full reproduction requires

# the corresponding data, model weights and environment

# configuration.

# 

# \## Future Work

# 

# \- Improve decoder-only inference accuracy

# \- Optimize conditional latent prior distributions

# \- Improve generalization to unseen target poses

# \- Integrate collision-aware inverse kinematics

# \- Evaluate real-time robotic applications

# 

# \## Author

# 

# Alaa Alshroukh

# 

# M.Sc. Neurorobotics

# B.Sc. Mechatronics

# 

# Research interests: Artificial Intelligence, Machine

# Learning, Generative Models and Robotics.

