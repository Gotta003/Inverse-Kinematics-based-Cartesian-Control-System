import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from src.utils.helper import deg_to_rad, vectorial_product

JOINT_NAMES=(
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINT_NAMES=JOINT_NAMES+("gripper",)
N_JOINTS=len(JOINT_NAMES)

# ------------------------------------
# FORWARD KINEMATICS
# ------------------------------------

theta_cal = np.arctan2(0.048660291, 0.998815386)
M = np.array([
    [1, 0, 0, 0.3913619],
    [0, np.cos(theta_cal), -np.sin(theta_cal), -0.0000113],
    [0, np.sin(theta_cal), np.cos(theta_cal), 0.2264687],
    [0, 0, 0, 1],
])
OMEGA = np.array([
    [0, 0, -1],   # shoulder_pan
    [0, 1, 0],   # shoulder_lift
    [0, 1, 0],   # elbow_flex
    [0, 1, 0],   # wrist_flex
    [-1, 0, 0],   # wrist_roll
])
POSITIONS = np.array([
    [0.0388353, -0.0000000, 0.0624000],   # shoulder_pan
    [0.0692345, -0.0182778, 0.1166000],   # shoulder_lift
    [0.0972345, -0.0182778, 0.2291700],   # elbow_flex
    [0.2321345, -0.0182778, 0.2343700],   # wrist_flex
    [0.2932345, -0.0001778, 0.2343700],   # wrist_roll
])

V = vectorial_product(POSITIONS, OMEGA)

# ------------------------------------
# TEST, VAL, DEPLOYMENT
# ------------------------------------
POS_TOL = 1e-5
ROT_TOL = 1e-5
RND_SEED = 0
N_RANDOMS = 200
LOOP_HZ=50 # Use between 50-100, bus can't handle much higher
MOVE_TIME=3.0
SETTLE_TIME=1.0
LIMIT_MARGIN=0.05
PLOT_PERIOD=0.15

MATH_POSES = {
    "zero": [0, 0, 0, 0, 0],
    "pan_plus": [1.0, 0, 0, 0, 0],
    "pan_minus": [-1.0, 0, 0, 0, 0],
    "lift_forward": [0, 0.8, 0, 0, 0],
    "elbow_up": [0, 0, -1.0, 0, 0],
    "wrist_down": [0, 0, 0, 1.2, 0],
    "roll": [0, 0, 0, 0, 1.5],
    "folded": [0, -1.5, -1.5, 1.0, 0],
    "mixed": [0.5, 0.4, -0.6, 0.9, -1.0],
}

POSES = {
    "zero": [0.0, 0.0, 0.0, 0.0, 0.0],
    "elbow_up": [0.0, 0.0, -0.6, 0.3, 0.0],
    "high_reach": [0.0, -0.5, -0.4, 0.4, 0.0],
    "reach_forward": [0.0, 0.4, -0.3, 0.6, 0.0],
    "wrist_down": [0.0, 0.0, 0.0, 1.2, 0.0],
    "compact": [0.0, -0.6, 0.9, 0.5, 0.0],
    "side_mixed": [0.4, 0.3, -0.3, 0.8, 0.5],
}

# ------------------------------------
# INVERSE KINEMATICS
# ------------------------------------
IK_MAX_ITERATIONS=200
IK_RESTARTS=15
IK_W_ROT=0.1
IK_STALL_ITERATIONS=20
IK_POS_TOL=1e-4
IK_ROT_TOL=1e-3
IK_MAX_JOINT_STEP=0.2
IK_EPS_POS=0.02
IK_LAMBDA_POS=0.02
IK_EPS_ORI=0.05        # sigma threshold that activates damping on the secondary (orientation) task
IK_LAMBDA_ORI=0.05     # max damping on the secondary task
IK_MAX_POS_ERR=0.05    # m, clip on the position error fed to the solver
IK_MAX_ORI_ERR=0.5     # rad, clip on the orientation error fed to the solver
IK_BACKTRACK=6         # max step halvings when the merit function increases
IK_STALL_REL=1e-4      # relative merit improvement that counts as progress
IK_MIN_STEP=1e-10      # rad, below this the step is considered vanished (stationary)

IK_TARGETS={
    "front_mid": ([250.0, 0.0, 150.0], 30.0),
    "front_low": ([280.0, 0.0, 80.0], 60.0),
    "front_high": ([220.0, 0.0, 300.0], 0.0),
    "near_down": ([180.0, 0.0, 100.0], 70.0),
    "far": ([320.0, 0.0, 120.0], 20.0),
    "left": ([220.0, 120.0, 120.0], 45.0),
    "right": ([220.0, -120.0, 120.0], 45.0),
    "position_only": ([260.0, 60.0, 180.0], None),
}

IK_UNREACHABLE={
    "beyond_reach": ([500.0, 0.0, 150.0], None),
    "too_high": ([0.0, 0.0, 600.0], None),
    "pitch_up_far": ([330.0, 0.0, 120.0], -60.0),
    "inside_base": ([60.0, 0.0, 40.0], 90.0),
}

# ------------------------------------
# TRAJECTORY GENERATION
# ------------------------------------
HOME_POSE_DEG=(0.0, -14.0, 16.0, -2.0, 0.0)
REST_POSE_DEG=(-0.3, -102.5, 95.9, 75.0, -5.2)
PEN_LIFT=0.02
TRAJ_IK_ERR_MAX=1e-3
TRAJ_FF_TAU=0.07
TRAJ_KI=2.2
TRAJ_ERR_TAU=0.08
TRAJ_DEADBAND_DEG=(0.2, 0.5, 0.8, 0.2, 0.0)
TRAJ_DB_KICK=0.0
TRAJ_DB_MIN_DEG=0.1
TRAJ_I_MAX_DEG=6.0
TRAJ_IK_TOL=1e-6
TRAJ_IK_ITERS=80
TRAJ_JOINT_V_MAX=1.0
TRAJ_JOINT_A_MAX=3.0
TRAJ_T_MIN=0.20
TRAJ_APPROACH_T_MIN=1.0
Z_SAFE=0.02
REACH_TOL=0.005
TRAJ_V_MAX=0.04 
TRAJ_A_MAX=0.20 
TRAJ_DWELL=0.4
SHAPE_SIZE=0.08
SHAPE_CENTRE_VERTICAL=(0.28, 0.0)
SHAPE_Z_VERTICAL=0.20
SHAPE_CENTRE=(0.24, 0.0)
SHAPE_Z=0.10
SHAPE_PITCH_DEG={
    "horizontal": 45.0,
    "vertical": 0.0,
}