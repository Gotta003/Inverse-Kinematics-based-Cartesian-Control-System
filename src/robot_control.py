"""
robot_control.py

Run:
    python src/robot_control.py     checks and runs starts -> home -> start in MuJoCo
"""

import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import csv
import time
import mujoco
import numpy as np

from src.forward_kinematics import SO_101_fk
from src.inverse_kinematics import inverse_kinematics, pitch_of
from src.utils.constants import LOOP_HZ, HOME_POSE_DEG, REST_POSE_DEG, TRAJ_IK_ERR_MAX, TRAJ_JOINT_V_MAX, Z_SAFE, JOINT_NAMES, REACH_TOL, TRAJ_FF_TAU, TRAJ_I_MAX_DEG, TRAJ_KI, TRAJ_ERR_TAU, TRAJ_DEADBAND_DEG, TRAJ_DB_KICK, TRAJ_DB_MIN_DEG
from src.utils.limits import inv_kin_limits
from src.utils.sim_checks import contacts, check_path
from src.trajectory import TRANSITION, transition_plan, go_to_plan

IMPLEMENTED=True
SCENE_XML=REPO_ROOT/"model_files"/"scene.xml"
DATA_DIR=REPO_ROOT/"results"/"data"
FIG_DIR=REPO_ROOT/"results"/"figures"
DT=1.0/LOOP_HZ
HOME=np.radians(HOME_POSE_DEG)
REST=np.radians(REST_POSE_DEG)
TO_HOME=-3
TO_START=-4
START_PHASES=(TO_HOME, TO_START)
PHASES={
    TRANSITION: "transition",
    TO_HOME: "start -> home",
    TO_START: "home -> start",
}

def phase_of(seg):
    "Readable name of segment"
    return PHASES.get(int(seg), "path")

def gripper_to_sim(g):
    """Gripper command of real arm (0-100) -> Mujoco [rad]"""
    return g*np.pi/100.0

def session_plan(q_a, q_b, phase=TRANSITION):
    """Joint-space move q_a->q_b"""
    plan=transition_plan(q_a, q_b)
    plan.seg=np.full(len(plan.t), phase)
    return plan

_MODEL=None

def _model():
    """MuJoCo model used for the checks"""
    global _MODEL
    if _MODEL is None:
        m=mujoco.MjModel.from_xml_path(str(SCENE_XML))
        _MODEL=(m, mujoco.MjData(m))
    return _MODEL

def limit_bands(plan, q_start, lim):
    """Allowed range of every sample"""
    lo=np.tile(lim[:,0], (len(plan.q), 1))
    hi=np.tile(lim[:,1], (len(plan.q), 1))
    near=np.isin(plan.seg, START_PHASES)
    lo[near]=np.minimum(lo[near], q_start)
    hi[near]=np.maximum(hi[near], q_start)
    return lo, hi

def check_plan(plan, q_start, gripper=0.0, limits=None, ik_err_max=TRAJ_IK_ERR_MAX, joint_v_max=TRAJ_JOINT_V_MAX, z_safe=Z_SAFE, every=2):
    """Every check of JointPlan before it is executed pass or not.
    
    Return (
        checks [(name, ok, [detail lines])],
        notes [str]
    )
    """
    m, d=_model()
    lim=inv_kin_limits() if limits is None else np.asarray(limits, dtype=float)
    q_start=np.asarray(q_start, dtype=float)
    q=plan.q
    near=np.isin(plan.seg, START_PHASES)
    on=plan.seg>=0
    checks=[]
    notes=[]
    # 1) PLANNER: IK error along Cartesian path, so problems found while planning
    lines=[]
    ok=bool(getattr(plan, "ok", True))
    if on.any():
        err=float(plan.ik_err[on].max())
        ok&=err<=ik_err_max
        lines.append(f"max planned TCP error {err*1000:.4f} mm (limit {ik_err_max*1000:.1f} mm)")
    lines+=list(getattr(plan, "problems", []))
    checks.append(("planner/IK along the path", ok, lines or ["joint-space move, no Cartesian req"]))
    # 2) JOINT LIMITS
    if near.any():
        out=[(JOINT_NAMES[j], np.degrees(q_start[j]), np.degrees(lim[j, 0] if q_start[j]<lim[j,0] else lim[j,1])) for j in range(5) if not lim[j,0]<=q_start[j]<=lim[j,1]]
        if out:
            notes.append("start config outside the IK limits: "+", ".join(f"{n} {v:.1f} deg (limit {l:.1f})" for n, v, l in out))
    lo, hi=limit_bands(plan, q_start, lim)
    below, above=lo-q, q-hi
    excess=np.maximum(below, above)
    lim_lines=[]
    for j in range(5):
        k=int(np.argmax(excess[:,j]))
        if excess[k,j]>1e-9:
            bound=lo[k,j] if below[k,j]>above[k,j] else hi[k,j]
            lim_lines.append(f"{JOINT_NAMES[j]}: {np.degrees(q[k, j]):.1f} deg beyond {np.degrees(bound):.1f} deg by {np.degrees(excess[k, j]):.2f} deg at t={plan.t[k]:.2f} s ({phase_of(plan.seg[k])})")
    ok_lim=not lim_lines
    if ok_lim:
        strict=~near
        if strict.any():
            margin=np.minimum(q-lo, hi-q)[strict]
            j=int(np.argmin(margin.min(axis=0)))
            lim_lines=[f"inside IK limits, closest: {JOINT_NAMES[j]} {np.degrees(margin[:, j].min()):.1f} deg from its limit"]
        else:
            lim_lines=["start <-> home"]
    checks.append(("joint limits", ok_lim, lim_lines))
    # 3) JOINT SPEED
    if len(q)>1:
        v=np.diff(q, axis=0)/DT
        k, j=np.unravel_index(int(np.argmax(np.abs(v))), v.shape)
        vmax=float(np.abs(v).max())
        checks.append(("joint speed", vmax<=joint_v_max*1.001, [f"peak {vmax:.2f} rad/s ({JOINT_NAMES[j]}, {phase_of(plan.seg[k])}, limit {joint_v_max} rad/s)"]))
    # 4) Collisions in MuJoCo
    g=gripper_to_sim(gripper)
    baseline=contacts(m, d, q_start, g) if near.any() else frozenset()
    if baseline:
        notes.append(f"contacts of start config (ignored on start<->home): {sorted(baseline)}")
    new={}
    for mask, allowed in ((near, baseline), (~near, frozenset())):
        idx=np.where(mask)[0]
        if len(idx):
            found, _=check_path(m, d, q[idx], allowed, g, every)
            for c, i in found.items():
                new.setdefault(c, idx[i])
    checks.append(("collisions (MuJoCo)", not new, [f"{c} first at t={plan.t[k]:.2f} s ({phase_of(plan.seg[k])})" for c, k in sorted(new.items(), key=lambda x: x[1])] or [f"no new contact in {len(q)} samples"]))
    # 5) TCP height: Z_SAFE
    z=np.array([SO_101_fk(x)[2,3] for x in q])
    z_start=float(SO_101_fk(q_start)[2,3])
    z_lines=[]
    ok_z=True
    for name, mask, z_lim in (
        ("strict", ~near, z_safe),
        ("start<->home", near, min(z_safe, z_start-0.005))
    ):
        if not mask.any():
            continue
        idx=np.where(mask)[0]
        k=int(idx[np.argmin(z[idx])])
        ok_z&=bool(z[k]>=z_lim)
        z_lines.append(f"{name}: lowest {z[k]*1000:.1f} mm at t={plan.t[k]:.2f} s ({phase_of(plan.seg[k])}), limit {z_lim*1000:.1f} mm")
    checks.append(("TCP height", ok_z, z_lines))
    return checks, notes

def all_passed(checks):
    """True if every check passed"""
    return all(c[1] for c in checks)

def print_checks(checks, notes=()):
    """Print the checks as PASS/FAIL"""
    print("Checks:")
    for name, ok, lines in checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:28s} {lines[0]}")
        for line in lines[1:]:
            print(f"        {'':28s} {line}")
    for n in notes:
        print(f"    note: {n}")

def reached(p_tcp, p_target, tol=REACH_TOL):
    """Target reached: TCP within tol [m]"""
    return bool(np.linalg.norm(np.asarray(p_tcp)-np.asarray(p_target))<=tol)

def distance_to_path(points, traj, n=6000):
    """Distance [m] of every point to the drawn pieces of a Cartesian Trajectory: nearest vertex of a fine polyline of every piece, then exact projection on its two neighbouring chords"""
    out=np.full(len(points), np.inf)
    total=max(sum(s.piece.length for s in traj.segments if s.pen), 1e-12)
    for sg in traj.segments:
        if not sg.pen:
            continue
        m=max(2, int(n*sg.piece.length/total))
        P=np.array([sg.piece.at(l)[0] for l in np.linspace(0.0, sg.piece.length, m)])
        for i, x in enumerate(points):
            j=int(np.argmin(np.linalg.norm(P-x, axis=1)))
            for a,b in ((P[max(j-1, 0)], P[j]), (P[j], P[min(j+1, len(P)-1)])):
                ab=b-a
                t=0.0 if ab@ab<1e-18 else float(np.clip((x-a)@ab/(ab@ab), 0.0, 1.0))
                out[i]=min(out[i], float(np.linalg.norm(x-(a+t*ab))))
    return out

def evaluate(motion_plan, meas, tol=REACH_TOL):
    """Errors of an executed MotionPlan from measured joints"""
    plan=motion_plan.plan
    n=len(meas)
    tcp=np.array([SO_101_fk(q)[:3, 3] for q in meas]).reshape(-1, 3)
    on=plan.seg[:n]>=0
    track=np.full(n, np.nan)
    track[on]=np.linalg.norm(tcp[on]-plan.p_des[:n][on], axis=1)
    traj=motion_plan.path.traj
    pen=np.zeros(n, dtype=bool)
    pen[on]=[traj.segments[s].pen for s in plan.seg[:n][on]]
    to_path=np.full(n, np.nan)
    if pen.any():
        to_path[pen]=distance_to_path(tcp[pen], traj)
    rows=[]
    for label, p, _, t_end in traj.targets():
        k=int(round((motion_plan.t_path0+t_end)/DT))-1
        if k>=n:
            rows.append((label, p, None, False))
            continue
        err=float(np.linalg.norm(tcp[k]-p))
        rows.append((label, p, err, reached(tcp[k], p, tol)))
    return tcp, track, to_path, rows

def metrics(motion_plan, meas, seen=(), tol=REACH_TOL):
    """One row of the results table of an executed motion and the arrays of evaluate()"""
    tcp, track, to_path, rows=evaluate(motion_plan, meas, tol)
    done=[r for r in rows if r[2] is not None]
    row={
        "motion": motion_plan.spec.name,
        "description": motion_plan.spec.describe(),
        "samples": f"{len(meas)}/{len(motion_plan.plan.q)}",
        "path_time_s": round(float(motion_plan.path.duration), 2),
        "track_rms_mm": round(float(np.sqrt(np.nanmean(track**2))*1000), 3),
        "track_max_mm": round(float(np.nanmax(track)*1000), 3),
        "path_rms_mm": round(float(np.sqrt(np.nanmean(to_path**2))*1000), 3),
        "path_max_mm": round(float(np.nanmax(to_path)*1000), 3),
        "reached": f"{sum(r[3] for r in rows)}/{len(rows)}",
        "corner_err_max_mm": round(max((r[2] for r in done), default=float("nan"))*1000, 3),
        "contacts": " ".join("-".join(c) for c in sorted(seen)) or "none",
    }
    return row, (tcp, track, to_path, rows)

def move_to(executor, target_position, pitch=None, cartesian=True, limits=None, tol=REACH_TOL, on_sample=None, stop=None, confirm=None):
    """Cartesian command target_position=[x,y,z] [m] and tool pitch [rad] from the executor's current pose
    plan -> check_plan -> confirm(plan, checks) -> execute -> reached
    """
    p=np.asarray(target_position, dtype=float)
    q0=np.asarray(executor.q, dtype=float)
    mode="position" if pitch is None else "pitch"
    if cartesian:
        plan=go_to_plan(q0, p, pitch, mode=mode, limits=limits)
    else:
        r=inverse_kinematics(p, q0=q0, mode=mode, pitch=pitch, limits=limits)
        plan=transition_plan(q0, r.q)
        if not r.success:
            plan.ok=False
            plan.problems.append(f"target not reachable: IK {r.status}, error {r.pos_err*1000:.1f} mm")
    checks, notes=check_plan(plan, executor.q_start, executor.gripper, limits)
    out={
        "plan": plan,
        "checks": checks,
        "notes": notes,
        "executed": False,
        "measured": None,
        "error": None,
        "reached": False,
    }
    if not all_passed(checks) or (confirm is not None and not confirm(plan, checks)):
        return out
    meas, _=executor.run(plan, on_sample, stop)
    out["executed"]=True
    out["measured"]=meas
    if len(meas):
        err=float(np.linalg.norm(SO_101_fk(meas[-1])[:3, 3]-p))
        out["error"]=err
        out["reached"]=reached(SO_101_fk(meas[-1])[:3, 3], p, tol)
    return out

def save_run(name, motion_plan, meas, ev, sent=None):
    """CSV of an executed motion"""
    tcp, track, to_path, _=ev
    plan=motion_plan.plan
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path=DATA_DIR/f"trajectory_{name}.csv"
    with open(path, "w", newline="") as f:
        w=csv.writer(f)
        has_sent=sent is not None and len(sent)==len(meas)
        w.writerow(["t", "segment"]+[f"des_{a}" for a in "xyz"]+[f"tcp_{a}" for a in "xyz"]+["track_err_mm", "path_err_mm"]+[f"cmd_{j}" for j in JOINT_NAMES]+[f"meas_{j}" for j in JOINT_NAMES]+([f"sent_{j}" for j in JOINT_NAMES] if has_sent else []))
        for k in range(len(meas)):
            w.writerow([f"{plan.t[k]:.3f}", int(plan.seg[k])]+list(plan.p_des[k])+list(tcp[k])+[track[k]*1000, to_path[k]*1000]+list(plan.q[k])+list(meas[k])+(list(sent[k]) if has_sent else []))
    return path

def append_summary(row, file="trajectory_runs.csv"):
    """Append a metrics() row"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path=DATA_DIR/file
    new=not path.exists()
    with open(path, "a", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    return path

def plot_run(name, motion_plan, meas, ev, where="MuJoCo"):
    """2x2 figure of an exec motion, drawing plane, tracking and path error, TCP speed (quintic vs measured)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tcp, track, to_path, rows=ev
    plan=motion_plan.plan
    traj=motion_plan.path.traj
    n=len(meas)
    t=plan.t[:n]
    on=plan.seg[:n]>=0
    vertical=motion_plan.spec.plane=="vertical" and motion_plan.spec.kind!="waypoints"
    ix, iy=(1,2) if vertical else (1,0)
    fig, ax=plt.subplots(2, 2, figsize=(11,8))
    a=ax[0,0]
    for sg in traj.segments:
        pts=np.array([sg.piece.at(l)[0] for l in np.linspace(0, sg.piece.length, 60)])
        a.plot(pts[:, ix]*1000, pts[:, iy]*1000, color="0.65", lw=3 if sg.pen else 1, ls="-" if sg.pen else "--")
    a.plot(tcp[on, ix]*1000, tcp[on, iy]*1000, color="C0", lw=1.1)
    for label, p, err, ok in rows:
        if label not in ("pen_up", "travel", "pen_down"):
            a.plot(p[ix]*1000, p[iy]*1000, "o", color="C2" if ok else "C3", ms=5)
    a.invert_xaxis()
    a.set_aspect("equal")
    a.margins(0.1)
    a.set(xlabel="y [mm]  (left +)", ylabel="z [mm]  (up +)" if vertical else "x [mm]  (forward +)", title=("front view" if vertical else "top view")+" - grey: path, blue: measured TCP, green: reached")
    a=ax[0, 1]
    a.plot(t, track*1000, label="tracking |TCP-desired(t)|")
    a.plot(t, to_path*1000, label="path |TCP-closest path point|")
    a.set(xlabel="t [s]", ylabel="[mm]", title="position error")
    a.legend(fontsize=8)
    a=ax[1, 0]
    v_des=np.full(n, np.nan)
    for k in np.where(on)[0]:
        v_des[k]=np.linalg.norm(traj.sample(min(t[k]-motion_plan.t_path0, traj.duration))[1])
    v_meas=np.r_[np.nan, np.linalg.norm(np.diff(tcp, axis=0), axis=1)/DT]
    a.plot(t, v_des*1000, label="desired (quintic)", lw=2)
    a.plot(t, np.where(on, v_meas, np.nan)*1000, label=where, lw=1)
    a.set(xlabel="t [s]", ylabel="TCP speed [mm/s]", title="TCP speed along the path")
    a.legend(fontsize=8)
    a=ax[1, 1]
    v=np.diff(plan.q[:n], axis=0)/DT
    for j in range(5):
        a.plot(t[1:], v[:,j], label=JOINT_NAMES[j], lw=1)
    a.axvspan(t[0], motion_plan.t_path0, color="0.92", zorder=0)
    a.set(xlabel="t [s]", ylabel="[rad/s]", title="commanded joint speeds (grey: transition)")
    a.legend(fontsize=7)
    fig.suptitle(f"{motion_plan.spec.describe()} - {where}")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out=FIG_DIR/f"trajectory_{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out

class SimExecutor:
    """Streams JointPlans at LOOP_HZ to MuJoCo position actuators"""
    def __init__(self, q_start=HOME, gripper=0.0, viewer=False, realtime=True):
        self.m=mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.d=mujoco.MjData(self.m)
        self.floor={i for i in range(self.m.ngeom) if self.m.geom(i).name=="floor"}
        self.gripper=float(gripper)
        self.realtime=realtime
        self.viewer=None
        self.q_start=np.asarray(q_start, dtype=float).copy()
        if viewer:
            try:
                self.open_viewer()
            except Exception as e:
                print(f"[WARN] MuJoCo viewer not available ({e})")
                self.viewer=None
        self.reset(self.q_start)
        
    def open_viewer(self):
        """Open MuJoCo passive viewer"""
        if self.viewer is None or not self.viewer.is_running():
            import os
            if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                raise RuntimeError("no display")
            from mujoco import viewer as mj_viewer
            self.viewer=mj_viewer.launch_passive(self.m, self.d)
            self.viewer.sync()
        
    def reset(self, q):
        """Put simulated arm at rest at config q"""
        q=np.asarray(q, dtype=float)
        g=gripper_to_sim(self.gripper)
        self.d.qpos[:]=0.0
        self.d.qpos[:5]=q
        self.d.qpos[5]=g
        self.d.qvel[:]=0.0
        self.d.ctrl[:5]=q
        self.d.ctrl[5]=g
        mujoco.mj_forward(self.m, self.d)
        self.q=q.copy()
        self._sync()
        
    def _sync(self):
        """Refresh the viewer if it is open"""
        if self.viewer is not None:
            if self.viewer.is_running():
                self.viewer.sync()
            else:
                self.viewer=None

    def contacts_now(self):
        """Current contacts in format contacts()"""
        out=set()
        for c in self.d.contact[:self.d.ncon]:
            b1=self.m.body(self.m.geom_bodyid[c.geom1]).name
            b2=self.m.body(self.m.geom_bodyid[c.geom2]).name
            if c.geom1 in self.floor or c.geom2 in self.floor:
                out.add(("floor", b2 if c.geom1 in self.floor else b1, "floor"))
            else:
                out.add(("self", *sorted((b1, b2))))
        return out
    
    def run(self, plan, on_sample=None, stop=None):
        """Execute JointPlan with on_sample(k, q_meas) after every sample and stop() returns True when motion ends. Returns the measured joints and the contacts seen that the start pose does not have"""
        meas=[]
        seen=set()
        base=contacts(*_model(), self.q_start, gripper_to_sim(self.gripper)) if np.isin(plan.seg, START_PHASES).any() else set()
        n_sub=max(1, round(DT/self.m.opt.timestep))
        t0=time.perf_counter()
        for k, qk in enumerate(plan.q):
            if stop is not None and stop():
                self.d.ctrl[:5]=self.q
                break
            self.d.ctrl[:5]=qk
            for _ in range(n_sub):
                mujoco.mj_step(self.m, self.d)
            q=self.d.qpos[:5].copy()
            meas.append(q)
            seen|=self.contacts_now()-base
            self.q=q
            if on_sample is not None:
                on_sample(k, q)
            self._sync()
            if self.realtime:
                time.sleep(max(0.0, (k+1)*DT-(time.perf_counter()-t0)))
        return np.array(meas).reshape(-1, 5), seen
    
    def close(self):
        """Close the viewer"""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer=None

class Compensator:
    """Correction of the joint commands from the joints read back: q_cmd=q_plan+tau*qdot_plan+b,    b <- clip(b+ki*dt*(q_plan-q_meas), +-b_max)"""
    def __init__(self, tau=TRAJ_FF_TAU, ki=TRAJ_KI, b_max=np.radians(TRAJ_I_MAX_DEG), limits=None, deadband=np.radians(TRAJ_DEADBAND_DEG), kick=TRAJ_DB_KICK, db_min=np.radians(TRAJ_DB_MIN_DEG), e_tau=TRAJ_ERR_TAU):
        self.tau=float(tau)
        self.ki=float(ki)
        self.b_max=float(b_max)
        self.e_tau=float(e_tau)
        self.lim=inv_kin_limits() if limits is None else np.asarray(limits, dtype=float)
        self.b=np.zeros(5)
        self._e=np.zeros(5)
        self.deadband=np.broadcast_to(np.asarray(deadband, dtype=float), (5,)).copy()
        self.q_meas=None
        self.kick=float(kick)
        self.db_min=float(db_min)
        
    @property
    def enabled(self):
        """False if both terms switched off"""
        return self.tau>0.0 or self.ki>0.0 or (self.kick>0.0 and self.deadband.any())
    
    def prepare(self, plan):
        """Planned joint speeds and which samples are corrected"""
        self._e[:]=0.0
        qd=np.gradient(plan.q, DT, axis=0) if len(plan.q)>1 else np.zeros_like(plan.q)
        return qd, ~np.isin(plan.seg, START_PHASES)
    
    def command(self, q_plan, qd_plan, active):
        """Joint command for one sample"""
        if not active or not self.enabled:
            return np.asarray(q_plan, dtype=float)
        cmd=q_plan+self.tau*qd_plan+self.b
        if self.kick>0.0 and self.q_meas is not None:
            e=np.asarray(q_plan)-self.q_meas
            cmd=cmd+np.where(np.abs(e)>self.db_min, self.kick*self.deadband*np.sign(e), 0.0)
        return np.clip(cmd, self.lim[:,0], self.lim[:,1])
    
    def update(self, q_plan, q_meas, active):
        """integrate the error read back (low-pass filtered to reject stick-slip resonance)"""
        self.q_meas=np.asarray(q_meas, dtype=float).copy()
        if not active:
            self.b[:]=0.0
            self._e[:]=0.0
            return
        e=np.asarray(q_plan, dtype=float)-self.q_meas
        a=DT/(self.e_tau+DT) if self.e_tau>0.0 else 1.0
        self._e=self._e+a*(e-self._e)
        self.b=np.clip(self.b+self.ki*DT*self._e, -self.b_max, self.b_max)

class RealExecutor:
    """Same interface on SO-101 (src/arm.py)"""
    def __init__(self, port, robot="jarvis", gripper=None, arm=None, compensator=None):
        if arm is None:
            from src.arm import Arm
            arm=Arm.connect(robot, port)
        self.arm=arm
        self.comp=Compensator(limits=inv_kin_limits(robot) if port else None) if compensator is None else compensator
        start=arm.read()
        self.start=start
        self.gripper=float(start.get("gripper", 0.0) if gripper is None else gripper)
        self.q_start=np.array([start[j] for j in JOINT_NAMES], dtype=float)
        self.q=self.q_start.copy()
        self.sent=None
        
    def run(self, plan, on_sample=None, stop=None):
        """Execute a JointPlan on the arm"""
        meas=[]
        sent=[]
        qd, active=self.comp.prepare(plan)
        t0=time.perf_counter()
        try:
            for k, qk in enumerate(plan.q):
                if stop is not None and stop():
                    self.arm.freeze()
                    break
                cmd=self.comp.command(qk, qd[k], active[k])
                self.arm.write({**dict(zip(JOINT_NAMES, cmd)), "gripper": self.gripper})
                now=self.arm.read()
                q=np.array([now[j] for j in JOINT_NAMES])
                self.comp.update(qk, q, active[k])
                meas.append(q)
                sent.append(cmd)
                self.q=q
                if on_sample is not None:
                    on_sample(k, q)
                time.sleep(max(0.0, (k+1)*DT-(time.perf_counter()-t0)))
        except KeyboardInterrupt:
            self.arm.freeze()
            print("\nInterrupted: arm frozen")
            raise
        finally:
            self.sent=np.array(sent).reshape(-1, 5)
        return np.array(meas).reshape(-1, 5), set()
    
    def close(self):
        """Freeze, then release the torque and disconnect"""
        try:
            self.arm.freeze()
        finally:
            self.arm.close()

if __name__=="__main__":
    np.set_printoptions(precision=1, suppress=True)
    ex=SimExecutor(REST, realtime=False)
    for title, plan in (
        ("start -> home", session_plan(REST, HOME, TO_HOME)),
        ("home -> start", session_plan(HOME, REST, TO_START)),
    ):
        print(f"\n{title}: {plan.duration:.1f} s")
        checks, notes=check_plan(plan, ex.q_start)
        print_checks(checks, notes)
        if all_passed(checks):
            meas, seen=ex.run(plan)
            print(f"Executed in MuJoCo, final joints {np.degrees(meas[-1])} deg, new contacts {sorted(seen) or 'none'}")