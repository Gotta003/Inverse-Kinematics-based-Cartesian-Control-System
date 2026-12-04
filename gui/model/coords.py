"""
coords.py 
Coordinates shown in the GUI in mm relative to the pan foot
"""
import numpy as np
from src.utils.constants import POSITIONS, N_JOINTS, OMEGA, V, M
from src.forward_kinematics import matrix_exp, SO_101_fk
from src.inverse_kinematics import pitch_of

PAN_FOOT=np.array([POSITIONS[0,0], POSITIONS[0,1], 0.0])

def rel(p):
    """Base frame [m] -> relative to pan foot [mm]"""
    return (np.asarray(p, dtype=float)-PAN_FOOT)*1000.0

def joints_points(q):
    """Points drawn as arm"""
    pts=[PAN_FOOT.copy()]
    T=np.eye(4)
    for i in range(N_JOINTS):
        pts.append((T@np.append(POSITIONS[i], 1.0))[:3])
        T=T@matrix_exp(OMEGA[i], V[i], q[i])
    pts.append((T@M)[:3,3])
    return np.array(pts)

def tcp_pose(q):
    """TCP position and tool pitch of q"""
    T=SO_101_fk(np.asarray(q, dtype=float))
    return T[:3,3], float(pitch_of(T[:3, :3]))

def base(p_mm):
    """Relative to pan foot -> base frame"""
    return np.asarray(p_mm, dtype=float)/1000.0+PAN_FOOT