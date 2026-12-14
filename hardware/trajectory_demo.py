"""
trajectory_demo.py - FINAL DEMONSTRATION

The TCP traces a predefined shape, writes a text or follows Cartesian waypoints P1 -> ... -> PN 

Outputs:
    results/data/trajectory_<name>_<sim|hw>.csv     planned and measured
    results/figures/trajectory_<name>_<sim|hw>.csv  drawing plane, errors, speeds
    results/data/trajectory_runs.csv                one row per executed motion
    
Run:
    python hardware/trajectory_demo.py                                   interactive session in MuJoCo (viewer)
    python hardware/trajectory_demo.py --port /dev/ttyACM0               interactive session on the real arm
    python hardware/trajectory_demo.py --shape square --dry-run          plan + checks only, nothing moves
    python hardware/trajectory_demo.py --port /dev/ttyACM0 --shape circle --size 0.04      small motion first
    python hardware/trajectory_demo.py --shape triangle --plane vertical
    python hardware/trajectory_demo.py --text IRM --size 0.04
    python hardware/trajectory_demo.py --waypoints "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10"
    python hardware/trajectory_demo.py --start compact --home 0 -30 30 60 0       other start (simulation) / home
"""
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import argparse

import numpy as np

from src.forward_kinematics import SO_101_fk
from src.inverse_kinematics import pitch_of
from src.robot_control import (
    TO_HOME,
    TO_START,
    RealExecutor,
    Compensator,
    SimExecutor,
    all_passed,
    append_summary,
    check_plan,
    metrics,
    move_to,
    plot_run,
    print_checks,
    save_run,
    session_plan,
)
from src import trajectory
from src.trajectory import PLANES, SHAPES, MotionSpec, plan_motion
from src.utils.constants import (
    HOME_POSE_DEG,
    POSES,
    REACH_TOL,
    REST_POSE_DEG,
    SHAPE_SIZE,
    TRAJ_DWELL,
    TRAJ_V_MAX,
)
from src.utils.limits import inv_kin_limits
from src.utils.sim_checks import contacts

TEXT=hasattr(trajectory, "text_path")         
MENU=list(SHAPES)+(["text"] if TEXT else [])+["waypoints", "goto"]
PLANNER_TODO="src/trajectory.py is not implemented yet"

def parse_q(items):
    """ 5 angles in deg -> joints [rad]"""
    items=[items] if isinstance(items, str) else list(items)
    if len(items)==1 and items[0]=="rest":
        return np.radians(REST_POSE_DEG)
    if len(items)==1 and items[0] in POSES:
        return np.asarray(POSES[items[0]], dtype=float)
    try:
        vals=[float(v) for item in items for v in item.replace(";", ",").split(",") if v.strip()]
    except ValueError:
        vals=[]
    if len(vals)!=5:
        raise SystemExit(f"--start/--home: 'rest', a pose in {list(POSES)} or 5 angles in deg")
    return np.radians(vals)
    
def fix_negative_values(argv):
    out=[]
    k=0
    while k<len(argv):
        a=argv[k]
        if a in ("--start", "--home") and k+1<len(argv) and argv[k+1].startswith("-") and "," in argv[k+1]:
            out.append(f"{a}={argv[k+1]}")
            k+=2
            continue
        out.append(a)
        k+=1
    return out

def spec_from(args, kind, **over):
    """MotionSpec from command-line args"""
    kw={
        "kind": kind,
        "plane": args.plane,
        "centre": tuple(args.centre) if args.centre else None,
        "z": args.z,
        "size": args.size,
        "pitch_deg": args.pitch,
        "sides": args.sides,
        "pen_lift": args.pen_lift,
        "v_max": args.vmax,
        "dwell": args.dwell
    }
    kw.update(over)
    return MotionSpec(**kw)

def confirm(hw, text):
    """Real arm: ask before moving"""
    return True if not hw else input(f"{text} Enter=run, n=cancel: ").strip().lower()!="n"

def checked(title, plan, ex, lim):
    """Print plan and checks, if every check passes is True"""
    print(f"\n{title}: {plan.duration:.1f} s")
    for n in getattr(plan, "notes", []):
        print(f"    note: {n}")
    checks, notes=check_plan(plan, ex.q_start, ex.gripper, lim)
    print_checks(checks, notes)
    ok=all_passed(checks)
    print("All checks passed." if ok else "PLAN REJECTED: nothing is moved")
    return ok

def back_to_start(ex, q_home, lim, hw, dry):
    """The arm goes back HOME and then Start pose"""
    if np.abs(ex.q-q_home).max()>np.radians(1.0):
        plan=session_plan(ex.q, q_home)
        if not checked("Plan back to HOME", plan, ex, lim):
            print("Move the arm by hand.")
            return False
        if not dry:
            ex.run(plan)
    plan=session_plan(q_home, ex.q_start, TO_START)
    if not checked("Plan HOME->Start", plan, ex, lim) or dry or not confirm(hw, "Back to start pose?"):
        return False
    ex.run(plan)
    return True

def ask(msg, default):
    "input with default"
    raw=input(f"{msg} [{default}]: ").strip()
    return raw if raw else str(default)

def menu_choice(args, last):
    """Next motion at HOME"""
    print("\nAt HOME. Motions:")
    for k in range(0, len(MENU), 6):
        print(" "+" ".join(f"{i+1:2d} {MENU[i]:10s}" for i in range(k, min(k+6, len(MENU)))))
    print(("    r  reoeat the last one" if last is not None else "")+"  q  quit: back to the start pose")
    raw=input("> ").strip().lower()
    if raw in ("q", "quit", "exit"):
        return None
    if raw=="r" and last is not None:
        return last
    kind=MENU[int(raw)-1] if raw.isdigit() and 1<=int(raw)<=len(MENU) else raw
    if kind not in MENU:
        print("?")
        return {}
    try:
        if kind=="goto":
            p=[float(v) for v in ask("Target x,y,z [m], base frame", "0.25, 0.0, 0.15").replace(",", " ").split()]
            pitch=ask("Tool pitch [deg], + = down, 'free' for position only", "45")
            return ("goto", np.array(p), None if pitch=="free" else np.radians(float(pitch)))
        if kind=="waypoints":
            return spec_from(args, "waypoints", waypoints=ask("Waypoints 'x,y,z; ...' [m]", "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10"))
        plane="vertical" if ask("Plane: h table, v wall in front", "h").lower().startswith("v") else "horizontal"
        size=float(ask("Size: side / diameter / letter height [m]", 0.04 if kind=="text" else args.size))
        over={
            "plane": plane,
            "size": size,
            "centre": None if plane!=args.plane else (tuple(args.centre) if args.centre else None),
            "z": None if plane!=args.plane else args.z
        }
        if kind=="text":
            over["text"]=ask("Text (A-Z, 0-9, '-', space)", "IRM")
        if kind in ("polygon", "star"):
            over["sides"]=int(ask("Sides" if kind=="polygon" else "Points", 6 if kind=="polygon" else 5))
        return spec_from(args, kind, **over)
    except ValueError as e:
        print(f"[input] {e}")
        return {}
            
def report(mp, meas, seen, hw, tol, sent=None):
    """Print and save the results of an executed motion."""
    row, ev=metrics(mp, meas, seen, tol)
    _, _, _, rows=ev
    print(f"\nResults ({'real arm' if hw else 'MuJoCo'}):")
    for label, p, err, ok in rows:
        if label in ("pen_up", "travel", "pen_down"):
            continue
        print(f"    {label:14s} target {np.round(p*1000, 1)} mm  "+("not reached (stopped)" if err is None else
              f"error {err*1000:5.2f} mm  {'REACHED' if ok else 'NOT reached'}"))
    print(f"    targets reached {row['reached']} (tolerance {tol*1000:.1f} mm)")
    print(f"    tracking error: RMS {row['track_rms_mm']:.2f} mm, max {row['track_max_mm']:.2f} mm")
    print(f"    path error:     RMS {row['path_rms_mm']:.2f} mm, max {row['path_max_mm']:.2f} mm")
    if seen:
        print(f"    contacts seen: {sorted(seen)}")
    name=f"{mp.spec.name}_{'hw' if hw else 'sim'}"
    print(f"Saved {save_run(name, mp, meas, ev, sent)}, {plot_run(name, mp, meas, ev, 'real arm' if hw else 'MuJoCo')} and a row in {append_summary({**row, 'where': 'hw' if hw else 'sim'})}")
    
def run_motion(choice, ex, q_home, lim, args, hw):
    """Plan, check and execute one menu choice from HOME"""
    if isinstance(choice, tuple):
        _, p, pitch=choice
        def go(plan, checks):
            print(f"\nPlan go to {np.round(p*1000, 1)} mm: {plan.duration:.1f} s"+"".join(f"\n  note: {n}" for n in plan.notes))
            print_checks(checks)
            return not args.dry_run and confirm(hw, "Go?")
        res=move_to(ex, p, pitch, limits=lim, tol=args.tol/1000.0, confirm=go)
        if not all_passed(res["checks"]):
            print_checks(res["checks"], res["notes"])
            print("PLAN REJECTED: nothing is moved")
        if res["executed"]:
            T=SO_101_fk(res["measured"][-1])
            print(f"    TCP {np.round(T[:3, 3]*1000, 1)} mm, pitch {np.degrees(pitch_of(T[:3, :3])):.1f} deg, error {res['error']*1000:.2f} mm: {'REACHED' if res['reached'] else ' NOT REACHED'}")
            plan=session_plan(ex.q, q_home)
            if checked("Plan back to HOME", plan, ex, lim):
                ex.run(plan)
        return
    try:
        print(f"\nMotion: {choice.describe()}")
        mp=plan_motion(choice, q_home, q_home, lim)
    except NotImplementedError:
        print(PLANNER_TODO)
        return
    if mp.plan is None:
        print(f"PLAN REJECTED: {'; '.join(mp.problems)}")
        return
    for sg in mp.path.traj.segments[:12]:
        print(f"    -> {sg.label:12s} {sg.piece.length*100:5.1f} cm in {sg.T:4.1f} s, then {sg.dwell:.1f} s stop")
    if len(mp.path.traj.segments)>12:
        print(f"    ... {len(mp.path.traj.segments)} pieces in total")
    if not checked("Plan HOME -> shape -> HOME", mp.plan, ex, lim) or args.dry_run or not confirm(hw, "Run it?"):
        return
    meas, seen=ex.run(mp.plan)
    report(mp, meas, seen, hw, args.tol/1000.0, getattr(ex, "sent", None))

def args_parse(argv=None):
    """Command-line arguments."""
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", choices=SHAPES, help="run this shape once (start -> home -> shape -> home -> start)")
    p.add_argument("--text", help="write this text once (A-Z, 0-9, '-', space)")
    p.add_argument("--waypoints", help="Option B, once: 'x,y,z; x,y,z; ...' [m] (base frame)")
    p.add_argument("--plane", choices=list(PLANES), default="horizontal", help="table (horizontal) or wall in front (vertical)")
    p.add_argument("--centre", type=float, nargs=2, default=None, metavar=("X", "Y"), help="shape centre [m] (default per plane)")
    p.add_argument("--z", type=float, default=None, help="height of the shape centre [m] (default per plane)")
    p.add_argument("--size", type=float, default=SHAPE_SIZE, help="side / width / diameter / letter height [m]")
    p.add_argument("--pitch", type=float, default=None, help="tool pitch held along the path, + = down [deg] (default per plane)")
    p.add_argument("--sides", type=int, default=6, help="polygon sides / star points")
    p.add_argument("--pen-lift", type=float, default=0.0, help="approach from above and lift at the end [m]")
    p.add_argument("--vmax", type=float, default=TRAJ_V_MAX, help="max TCP speed [m/s]")
    p.add_argument("--dwell", type=float, default=TRAJ_DWELL, help="stop at each corner / waypoint [s]")
    p.add_argument("--tol", type=float, default=REACH_TOL*1000, help="target reached within [mm]")
    p.add_argument("--port", help="serial port: real arm (default: MuJoCo)")
    p.add_argument("--robot", default="jarvis", help="calibration_files/<robot>.json")
    p.add_argument("--start", nargs="+", default=["rest"], help="simulation only: start configuration ('rest', a POSES name or 5 angles in deg)")
    p.add_argument("--home", nargs="+", default=[",".join(str(v) for v in HOME_POSE_DEG)], help="home of the session (POSES name or 5 angles in deg)")
    p.add_argument("--dry-run", action="store_true", help="plan and check only, nothing moves")
    p.add_argument("--no-correction", action="store_true", help="real arm: send the planned joints as they are (no servo lag / sag compensation), to compare")
    p.add_argument("--no-viewer", action="store_true", help="simulation without the MuJoCo viewer (faster than real time)")
    return p.parse_args(fix_negative_values(sys.argv[1:] if argv is None else argv))

def main(argv=None):
    """Start -> HOME, motions, HOME -> Start"""
    args=args_parse(argv)
    hw=args.port is not None
    try:
        lim=inv_kin_limits(args.robot)
    except FileNotFoundError:
        if hw:
            raise
        lim=inv_kin_limits(None)
        print(f"[WARN] calibration_files/{args.robot}.json not found: MuJoCo model limits used")
    q_home=parse_q(args.home)
    one_shot=None
    if args.shape:
        one_shot=spec_from(args, args.shape)
    elif args.text:
        one_shot=spec_from(args, "text", text=args.text)
    elif args.waypoints:
        one_shot=spec_from(args, "waypoints", waypoints=args.waypoints)
    ex=None
    try:
        if hw:
            ex=RealExecutor(args.port, args.robot, compensator=Compensator(tau=0.0, ki=0.0, kick=0.0, limits=lim) if args.no_correlation else None)
            print("Servo correction: "+("OFF (planned joints sent as they are)" if args.no_correction else f"ON (feed-forward {ex.comp.tau:.2f} s, integral {ex.comp.ki:.1f} 1/s, max {np.degrees(ex.comp.b_max):.0f} deg) deadband kick x{ex.comp.kick:.1f}"))
        else:
            ex=SimExecutor(parse_q(args.start), viewer=not(args.no_viewer or args.dry_run), realtime=not args.no_viewer)
        print(f"Start configuration [deg]: {np.round(np.degrees(ex.q_start), 1)} HOME [deg]: {np.round(np.degrees(q_home), 1)}")
        if not (np.all(q_home>=lim[:,0]) and np.all(q_home<=lim[:,1])) or contacts(*_check_model(), q_home):
            print("HOME REJECTED: outside the IK limits or in contact in MuJoCo")
            return
        to_home=session_plan(ex.q_start, q_home, TO_HOME)
        if not checked("Plan start -> HOME", to_home, ex, lim):
            return
        if hw and not args.dry_run and input("Run on the real arm? Type 'go': ").strip()!="go":
            return
        if not args.dry_run:
            print("To HOME...")
            ex.run(to_home)
        else:
            ex.q=q_home.copy()
        last=None
        while True:
            choice=one_shot if one_shot is not None else menu_choice(args, last)
            if choice is None:
                break
            if choice!={}:
                run_motion(choice, ex, q_home, lim, args, hw)
                last=choice
            if one_shot is not None:            
                break
        back_to_start(ex, q_home, lim, hw, args.dry_run)
    except NotImplementedError:
        print(PLANNER_TODO)
    except KeyboardInterrupt:
        print("\nInterrupted")
        if ex is not None and not args.dry_run:
            try:
                if not hw or input("Enter to go back to the start pose via HOME, s to stay: ").strip().lower()!="s":
                    back_to_start(ex, q_home, lim, hw, False)
            except KeyboardInterrupt:
                pass
    finally:
        if hw and ex is not None:
            input("\nHOLD ARM, then press Enter to release torque")
            ex.close()
        elif ex is not None:
            ex.close()

def _check_model():
    from src.robot_control import _model
    return _model()

if __name__=="__main__":
    main()