import numpy as np
from typing import Dict, List, Tuple
import pybullet as p
from geometrout.primitive import Cuboid, Sphere, Cylinder
from geometrout.transform import SE3
import time
import os
from typing import List, Union, Optional
from pykin.robots.bimanual import Bimanual
from pykin.kinematics.transform import Transform
from pykin.utils import plot_utils as p_utils
from pykin.utils.transform_utils import compute_pose_error
import klampt
from klampt.model import ik
from klampt import *





class DualArmRobot(object):

    # 7 joints per arm, with identical limits for both arms
    SINGLE_ARM_JOINT_LIMITS = np.array([
        (-2.96705972839, 2.96705972839),  # Joint 1 limits
        (-2.09439510239, 2.09439510239),  # Joint 2 limits
        (-2.96705972839, 2.96705972839),  # Joint 3 limits
        (-2.09439510239, 2.09439510239),  # Joint 4 limits
        (-2.96705972839, 2.96705972839),  # Joint 5 limits
        (-2.09439510239, 2.09439510239),  # Joint 6 limits
        (-3.05432619099, 3.05432619099),  # Joint 7 limits
    ])
    
    # Combine limits for both arms
    JOINT_LIMITS_ARMS = np.tile(SINGLE_ARM_JOINT_LIMITS, (2, 1))

    # Define neutral position for both arms (14 joints total)
    NEUTRAL = np.zeros(14)

    JOINT_GROUPS = {
        'right_arm': [
            'right_arm_joint',
            'right_lbr_iiwa_joint_1',
            'right_lbr_iiwa_joint_2',
            'right_lbr_iiwa_joint_3',
            'right_lbr_iiwa_joint_4',
            'right_lbr_iiwa_joint_5',
            'right_lbr_iiwa_joint_6',
            'right_lbr_iiwa_joint_7',
        ],
        'left_arm': [
            'left_arm_joint',
            'left_lbr_iiwa_joint_1',
            'left_lbr_iiwa_joint_2',
            'left_lbr_iiwa_joint_3',
            'left_lbr_iiwa_joint_4',
            'left_lbr_iiwa_joint_5',
            'left_lbr_iiwa_joint_6',
            'left_lbr_iiwa_joint_7',
        ],
    }

    # Update the link groups based on the URDF link names
    LINK_GROUPS = {
        'right_arm': [
            'right_lbr_iiwa_link_0',
            'right_lbr_iiwa_link_1',
            'right_lbr_iiwa_link_2',
            'right_lbr_iiwa_link_3',
            'right_lbr_iiwa_link_4',
            'right_lbr_iiwa_link_5',
            'right_lbr_iiwa_link_6',
            'right_lbr_iiwa_link_7',
        ],
        'left_arm': [
            'left_lbr_iiwa_link_0',
            'left_lbr_iiwa_link_1',
            'left_lbr_iiwa_link_2',
            'left_lbr_iiwa_link_3',
            'left_lbr_iiwa_link_4',
            'left_lbr_iiwa_link_5',
            'left_lbr_iiwa_link_6',
            'left_lbr_iiwa_link_7',
        ],
    }
    

    # Define accepted collisions if necessary
    ACCEPTED_COLLISIONS = []

    # Define end effector list for both arms
    EFF_LIST = {"right_lbr_iiwa_link_7", "left_lbr_iiwa_link_7"}


    def __init__(self, clid, right_end_effector_name, left_end_effector_name, urdf_path=None, verbose=False):
       # Define the necessary parameters
       self._name = "DualArmRobot"
       if urdf_path is None:
        urdf_path = "/home/alaa/internship/lib/python3.10/site-packages/jrl/urdfs/dualarm/dualarm_hands.urdf"
       self.urdf_path = urdf_path
       self.right_end_effector_name = right_end_effector_name
       self.left_end_effector_name = left_end_effector_name
       
       # Hardcoded DoFs for each arm based on prior analysis of the URDF file
       self.arm_dofs = {
            'right': 7,  
            'left': 7    
        }
       
       # Initialize joint angles for both arms
       self.right_arm_dofs = self.determine_dofs(self.right_end_effector_name)
       self.left_arm_dofs = self.determine_dofs(self.left_end_effector_name)
       self.joint_angles = np.zeros(self.right_arm_dofs + self.left_arm_dofs)

       
    
       self.actuated_joints_limits = {
            'right': self.SINGLE_ARM_JOINT_LIMITS,
            'left': self.SINGLE_ARM_JOINT_LIMITS
        }

        # Define active joints
       self.active_joints = {
        'right_arm': [
            'right_lbr_iiwa_joint_1', 'right_lbr_iiwa_joint_2', 'right_lbr_iiwa_joint_3',
            'right_lbr_iiwa_joint_4', 'right_lbr_iiwa_joint_5', 'right_lbr_iiwa_joint_6',
            'right_lbr_iiwa_joint_7'
        ],
        'left_arm': [
            'left_lbr_iiwa_joint_1', 'left_lbr_iiwa_joint_2', 'left_lbr_iiwa_joint_3',
            'left_lbr_iiwa_joint_4', 'left_lbr_iiwa_joint_5', 'left_lbr_iiwa_joint_6',
            'left_lbr_iiwa_joint_7'
        ]
    }

    # Other parameters
       base_link = "world"
       end_effector_link_name = left_end_effector_name  # Use the passed argument
       ignored_collision_pairs = []
       positional_repeatability_mm = 0.1
       rotational_repeatability_deg = 0.1

       
       # Additional code for DualArmRobot initialization
       self.clid = clid
       self.id = self.load(clid, self.urdf_path)

       # Load the kinematic model in Klamp't WorldModel
       self.kinWorld = klampt.WorldModel()
       self.kinWorld.loadRobot(self.urdf_path)
       self.robotKinematics = self.kinWorld.robot(0)

       # Print initialized parameters
       print("Name:", self._name)
       print("URDF Path:", self.urdf_path)
       print("Active Joints:", self.active_joints)
       print("Base Link:", base_link)
       print("End Effector Link Name:", end_effector_link_name)
       print("Ignored Collision Pairs:", ignored_collision_pairs)
       print("Positional Repeatability mm:", positional_repeatability_mm)
       print("Rotational Repeatability deg:", rotational_repeatability_deg) 
       
       

        # DualArmRobot-specific initialization 
       self.joint_angles = np.zeros(self.right_arm_dofs + self.left_arm_dofs)
    
    def determine_dofs(self, end_effector_name):
        # Determine the arm ('right' or 'left') from the end effector name
        arm = 'right' if 'right' in end_effector_name else 'left'
        return self.arm_dofs[arm]

    
    
    def end_effector_link_names(self) -> Dict[str, str]:
        """Returns the names of the end effector links for both arms."""
        return {
            'right': self.right_end_effector_name,
            'left': self.left_end_effector_name
        }

    @property
    def n_dofs(self) -> int:
        """Number of degrees of freedom, accounting for both arms."""
        # Assuming self.right_arm_joint_chain and self.left_arm_joint_chain are defined
        return sum([1 for joint in self.right_arm_joint_chain if joint.is_actuated]) + \
               sum([1 for joint in self.left_arm_joint_chain if joint.is_actuated])

    @property
    def actuated_joint_names(self) -> Dict[str, List[str]]:
        """Returns actuated joint names for both arms."""
        return {
            'right': [joint.name for joint in self.right_arm_joint_chain if joint.is_actuated],
            'left': [joint.name for joint in self.left_arm_joint_chain if joint.is_actuated]
        }

   
    def actuated_joints_limits(self) -> Dict[str, List[Tuple[float, float]]]:
        """Returns joint limits for both arms."""
        return {
            'right': [joint.limits for joint in self.right_arm_joint_chain if joint.is_actuated],
            'left': [joint.limits for joint in self.left_arm_joint_chain if joint.is_actuated]
        }

       
    def _init_dualarm_specifics(self):
        # Dual-arm specific initialization logic
        
        # setting up end effectors for both arms
        self.right_end_effector = self._klampt_robot.link(self.right_end_effector_name)
        self.left_end_effector = self._klampt_robot.link(self.left_end_effector_name)
        # Additional dual-arm specific setups...  

    def load(self, clid, urdf_path):
        return p.loadURDF(
            urdf_path,
            useFixedBase=True,
            physicsClientId=clid,
            flags=p.URDF_USE_SELF_COLLISION,
        )

    @staticmethod
    def random_configuration():
        limits = DualArmRobot.JOINT_LIMITS
        return (limits[:, 1] - limits[:, 0]) * (np.random.rand(7)) + limits[:, 0]

    @staticmethod
    def random_neutral(method="normal"):
        if method == "normal":
            return np.clip(
                DualArmRobot.NEUTRAL + np.random.normal(0, 1, 14),
                DualArmRobot.JOINT_LIMITS[:, 0],
                DualArmRobot.JOINT_LIMITS[:, 1],
            )
        if method == "uniform":
            # No need to clip this because it's always within range
            return DualArmRobot.NEUTRAL + np.random.uniform(0, 1, 14)
        elif method == "normal":
            pass
        else:
            assert False, "method must be either 'normal' or 'uniform'"
        #assert False, "method must be either normal or uniform"

    def getLinkInfo(self, print_dict=True):
        _link_name_to_index = {p.getBodyInfo(self.id)[0].decode('UTF-8'): -1, }
        for _id in range(p.getNumJoints(self.id)):
            _name = p.getJointInfo(self.id, _id)[12].decode('UTF-8')
            _link_name_to_index[_name] = _id
        if print_dict:
            print(_link_name_to_index)
        return _link_name_to_index

    def getJointInfo(self, print_dict=True):
        _joint_name_to_index = {}
        for _id in range(p.getNumJoints(self.id, self.clid)):
            jointInfo = p.getJointInfo(self.id, _id)
            _name = jointInfo[1].decode('UTF-8')

            if jointInfo[2] is not p.JOINT_FIXED:
                _joint_name_to_index[_name] = _id
        if print_dict:
            print(_joint_name_to_index)
        return _joint_name_to_index

    def getHandHomePose(self):
        return np.deg2rad([0, -10, 45, 45, 0, -10, 45, 45, 5, -5, 50, 45, 60, 25, 15, 45])

    def marionette(self, joint_values, fixedHand=True):
        # generate full config array if only arm angles are given
        if len(joint_values) == 14:
            config = np.zeros(46)
            config[0:7] = joint_values[0:7]  # right arm
            config[23:30] = joint_values[7:]  # left arm
            joint_values = config

        if fixedHand:
            joint_values[7:23] = self.getHandHomePose()
            joint_values[30:46] = self.getHandHomePose()

        for i in range(len(DualArmRobot.JOINT_GROUPS["all"])):
            p.resetJointState(
                self.id, DualArmRobot.JOINT_GROUPS["all"][i], joint_values[i], physicsClientId=self.clid)

    def visualize_trajectory(self, positions, times, stepSize=0.1):
        newTimes = np.linspace(times[0], times[-1], int(times[-1] / stepSize))
        positions = np.asarray(
            [np.interp(newTimes, times, positions[:, i]) for i in range(positions.shape[1])])

        velocities = np.asarray([np.diff(
            positions[i, :], prepend=positions[i, 0]) for i in range(positions.shape[0])])

        for i in range(len(newTimes)):
            for jidx in range(14):
                p.setJointMotorControl2(bodyIndex=self.robotID,
                                        jointIndex=DualArmRobot.JOINT_GROUPS["arms"][jidx],
                                        controlMode=p.POSITION_CONTROL,
                                        targetPosition=positions[jidx, i],
                                        targetVelocity=velocities[jidx, i],
                                        force=500,
                                        positionGain=0.03,
                                        velocityGain=1)

            self.bullet_client.stepSimulation()
            time.sleep(stepSize)

    def in_collision(self, obstacles, radius=0.0, check_self=False):
        """
        Checks whether the robot is in collision with the environment

        :return: Boolean
        """
        # Step the simulator (only enough for collision detection)
        p.performCollisionDetection(physicsClientId=self.clid)
        if check_self:
            if radius > 0.0:
                contacts = p.getClosestPoints(
                    self.id, self.id, radius, physicsClientId=self.clid
                )
            else:
                contacts = p.getContactPoints(
                    self.id, self.id, physicsClientId=self.clid
                )

            # Manually filter out fixed connections that shouldn't be considered
            filtered = []
            for c in contacts:
                # A link is always in collision with itself and its neighbors
                if abs(c[3] - c[4]) <= 1 and c[3] != 10 and c[4] != 10:
                    continue
                if c[3] in DualArmRobot.LINK_GROUPS["right_hand"] and c[4] in DualArmRobot.LINK_GROUPS["right_hand"]:
                    continue

                if c[3] in DualArmRobot.LINK_GROUPS["left_hand"] and c[4] in DualArmRobot.LINK_GROUPS["left_hand"]:
                    continue

                if c[3] in [1, 32] and c[4] in [1, 32]:
                    continue

                if c[3] in [1, 3] and c[4] in [1, 3]:
                    continue

                if c[3] in [1, 11] and c[4] in [1, 11]:
                    continue

                filtered.append(c)
            if len(filtered) > 0:
                return True

        # Iterate through all obstacles to check for collisions
        for id in obstacles:
            if radius > 0.0:
                contacts = p.getClosestPoints(
                    self.id, id, radius, physicsClientId=self.clid
                )
            else:
                contacts = p.getContactPoints(
                    self.id, id, physicsClientId=self.clid)

            filtered = []
            for c in contacts:
                if c[3] == 0 or c[4] == 0:
                    continue
                else:
                    filtered.append(c)
            if len(filtered) > 0:
                return True
        return False

    def fk(self, inWorld = False) -> List[SE3]:

        offsetX = -2
        offsetY = -2
        if inWorld:
            offsetX = 0
            offsetY = 0
        stateRight = p.getLinkState(
            self.id, DualArmRobot.LINK_GROUPS["right_arm"][-1], computeForwardKinematics=True)
        stateLeft = p.getLinkState(
            self.id, DualArmRobot.LINK_GROUPS["left_arm"][-1], computeForwardKinematics=True)

        se3Right = SE3(np.asarray(
            [stateRight[0][0]+offsetX, stateRight[0][1]+offsetY, stateRight[0][2]]), np.asarray(stateRight[1]))
        se3Left = SE3(np.asarray(
            [stateLeft[0][0]+offsetY, stateLeft[0][1]+offsetY, stateLeft[0][2]]), np.asarray(stateLeft[1]))
        return se3Right, se3Left
    
    def is_colliding(self, sim):
        if sim.in_collision(self, radius=0.02, check_self=False):
            return True
        if sim.in_collision(self, check_self=True):
            return True
        return False

    def collision_free_ik(self, sim, posRight: SE3, posLeft: SE3, retries=100) -> List[SE3]:
        right_obj = ik.objective(self.robotKinematics.link(40),R = list(posRight.so3.matrix.flatten(order='F')),t=list(posRight.pos))
        left_obj = ik.objective(self.robotKinematics.link(11),R = list(posLeft.so3.matrix.flatten(order='F')),t=list(posLeft.pos))


        solved = ik.solve_global([right_obj,left_obj], iters=1000,numRestarts=5, tol=0.001,startRandom=True)
        if solved:
            config_all = self.robotKinematics.getConfig()
        else:
            return None
        
        config = config_all[33:40] + config_all[4:11]

        isWithinRange = np.all((config >= DualArmRobot.JOINT_LIMITS_ARMS[0, :, 0]) & (
            config <= DualArmRobot.JOINT_LIMITS_ARMS[0, :, 1]))

        if not isWithinRange:
            return None
        
        self.marionette(config)

        if not self.is_colliding(sim):
            return config

        else:
            return None