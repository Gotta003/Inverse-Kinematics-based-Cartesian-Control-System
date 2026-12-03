"""
sim_checks.pyramid

Collision checks in MujoCo, used before any motion of the real arm:
    contacts(m, d, q)               contacts at one configuration
    check_path(m, d, Q, allowed)    new contacts and TCP height along joint traj
"""

import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from src.utils.constants import N_JOINTS
from src.forward_kinematics import SO_101_fk


def contacts(m, d, q, gripper=0.0):
    """Checks that there is no contact with the robot components and with teh floor"""
    d.qpos[:]=0.0
    d.qpos[:N_JOINTS]=q
    if m.nq>N_JOINTS:
        d.qpos[N_JOINTS]=gripper
    mujoco.mj_forward(m, d)
    out=set()
    for c in d.contact[:d.ncon]:
        n1=m.body(m.geom_bodyid[c.geom1]).name
        n2=m.body(m.geom_bodyid[c.geom2]).name
        if m.geom(c.geom1).name=="floor" or m.geom(c.geom2).name=="floor":
            out.add(("floor", n2 if m.geom(c.geom1).name=="floor" else n1, "floor"))
        else:
            out.add(("self", *sorted((n1, n2))))
    return out

def check_path(m, d, Q, allowed=frozenset(), gripper=0.0, every=1):
    """Contacts and TCP heigh along joint traj Q(N, 5)"""
    Q=np.atleast_2d(np.asarray(Q, dtype=float))
    new={}
    idx=list(range(0, len(Q), max(1, int(every))))
    if idx and idx[-1]!=len(Q)-1:
        idx.append(len(Q)-1)
    for k in idx:
        for c in contacts(m, d, Q[k], gripper)-set(allowed):
            new.setdefault(c, k)
    z=np.array([SO_101_fk(q)[2, 3] for q in Q])
    return new, z