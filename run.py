"""
run.py - SO-101 project launcher (started by ./run.sh)

Phase 1 - Forward kinematics
   1) FK tests (pytest)                      tests/test_fk.py
   2) FK validation vs MuJoCo                simulation/fk_validation.py
   3) FK check on the real arm               hardware/fk_hardware.py
   4) Simulation vs real arm                 hardware/sim_vs_real.py
Phase 2 - Jacobian and inverse kinematics
   5) Jacobian + IK tests (pytest)           tests/test_jacobian.py, tests/test_ik.py
   6) IK on the specified targets (MuJoCo)   simulation/ik_targets.py
   7) IK validation + figures (MuJoCo)       simulation/ik_validation.py
   8) IK check on the real arm               hardware/ik_hardware.py
Phase 3 - Trajectories and robot control
   9) Trajectory + control tests (pytest)    tests/test_trajectory.py, tests/test_gui.py
  10) Trajectory simulation (MuJoCo)         simulation/trajectory_sim.py
  11) Final demo in MuJoCo                   hardware/trajectory_demo.py
  12) Final demo on the real arm             hardware/trajectory_demo.py --port ...
  13) Control GUI                            gui/app.py
Tests and tools
  14) All tests (pytest)
  15) Check robot connection                 bus type + joint readings in radians
  16) Detect the port again
  17) Change robot (calibration file)
  18) Extract PoE                            tools/extract_poe_params.py
  19) Render DH frames figure                tools/render_dh_figure.py
   q) Quit
"""
import glob
import json
import os
import platform
import subprocess
import sys
import shutil
import time
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent
CONFIG_FILE=REPO_ROOT/".robot_config.json"
CALIB_DIR=REPO_ROOT/"calibration_files"
PYTHON=sys.executable

CYAN="\033[0;36m"
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
BOLD="\033[1m"
RESET="\033[0m"

def info(msg):
    """Print an information line (cyan)"""
    print(f"{CYAN}[INFO]{RESET} {msg}")
    
def ok(msg):
    """Print a success line (green)"""
    print(f"{GREEN}[OK]{RESET} {msg}")
    
def warn(msg):
    """Print a warning line (yellow)"""
    print(f"{YELLOW}[WARN]{RESET} {msg}")
    
def err(msg):
    """Print an error line (red)"""
    print(f"{RED}[ERROR]{RESET} {msg}")

def load_config():
    """Saved port and robot from .robot_config.json"""
    if CONFIG_FILE.is_file():
        try:
            return json.loads(CONFIG_FILE.read_text())
        except json.JSONDecodeError:
            warn(f"{CONFIG_FILE.name} is corrupted, starting fresh.")
    return {}

def menu(title, options):
    """Print a numbered menu and return the 0-based index chosen"""
    print(f"\n{BOLD}{title}{RESET}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}   {opt}")
    raw=input("> ").strip()
    if raw.isdigit() and 1<=int(raw)<=len(options):
        return int(raw)-1
    return None

VIEWER_SCRIPTS={"hardware/sim_vs_real.py", "hardware/trajectory_demo.py"}   # open the viewer unless --no-viewer

def run(cmd):
    """Run a command in the repo folder (on macOS, scripts that open the MuJoCo viewer are started with mjpython)"""
    if cmd and cmd[0]==PYTHON and platform.system()=="Darwin":
        viewer=any(a in ("--view", "--viewer") for a in cmd) or \
            (len(cmd)>1 and cmd[1] in VIEWER_SCRIPTS and "--no-viewer" not in cmd and "--dry-run" not in cmd)
        cmd=[viewer_python(viewer)]+list(cmd[1:])
    print(f"\n{CYAN}$ {' '.join(cmd)}{RESET}\n")
    try:
        return subprocess.call(cmd, cwd=REPO_ROOT)
    except KeyboardInterrupt:
        return 130

def ask(prompt, default):
    """Ask for a value if Enter keeps the default"""
    raw=input(f"{prompt} [{default}]: ").strip()
    return raw or str(default)

def ask_yes(prompt, default=False):
    """Yes/no question with Enter keeps the default"""
    d="Y/n" if default else "y/N"
    raw=input(f"{prompt} [{d}]: ").strip().lower()
    return default if not raw else raw.startswith("y")

def list_ports():
    """Serial ports that can be the arm (pyserial)"""
    try:
        from serial.tools import list_ports as lp
        return sorted(p.device for p in lp.comports())
    except ImportError:
        pass
    system=platform.system()
    if system=="Linux":
        patterns=["/dev/ttyACM*", "/dev/ttyUSB*"]
    elif system=="Darwin":
        patterns=["/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/cu.usbmodem*"]
    else:
        patterns=[]
    return sorted(p for pat in patterns for p in glob.glob(pat))

def port_is_valid(port):
    """True if the port exists and can be opened"""
    if not port or port not in list_ports():
        return False
    try:
        import serial    
        with serial.Serial(port, baudrate=1000000, timeout=0.1):
            pass
    except ImportError:
        return os.access(port, os.R_OK | os.W_OK) if os.name=="posix" else True
    except Exception as e:
        warn(f"{port} is present but cannot be opened: {e}")
        if "ermission" in str(e) and platform.system()=="Linux":
            warn("Fix once with: sudo usermod -aG dialout $USER (then log out and in)")
        return False
    return True

def detect_port():
    """Find arm's port by unplugging and re-plugging USB cable"""
    print(f"\n{BOLD}Finding the robot's serial port{RESET}")
    input("Make sure the arm's USB cable is CONNECTED, then press Enter...")
    before=set(list_ports())
    if not before:
        err("No serial ports found. Is the cable connected and the driver installed?")
        return None
    info(f"Ports now: {sorted(before)}")
    input("UNPLUG the arm's USB cable, then press Enter...")
    time.sleep(0.5)
    after=set(list_ports())
    gone=sorted(before-after)
    if len(gone)!=1:
        err(f"Expected exactly one port to disappear, got {gone or 'none'}.")
        return None
    port=gone[0]
    ok(f"The robot is on {port}")
    input("PLUG the cable back in, then press Enter...")
    for _ in range(20):
        if port in list_ports():
            break
        time.sleep(0.5)
    else:
        warn(f"{port} has not reappeared yet; it may get a different name")
        return None
    return port

def save_config(cfg):
    """Write the port and robot to .robot_config.json"""
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

def get_port(cfg, force_detect=False):
    """Saved port if still valid, otherwise detect it"""
    port=cfg.get("port")
    if not force_detect and port_is_valid(port):
        return port
    if port and not force_detect:
        warn(f"Saved port {port} is not valid any more.")
    while True:
        port=detect_port()
        if port and port_is_valid(port):
            cfg["port"]=port
            save_config(cfg)
            ok(f"Saved port {port} in {CONFIG_FILE.name}")
            return port
        if input("Try the detection again? [Y/n]: ").strip().lower()=="n":
            return None

def choose_robot(cfg):
    """Choose the calibration file of the arm"""
    names=sorted(p.stem for p in CALIB_DIR.glob("*.json"))
    if not names:
        err(f"No calibration files in {CALIB_DIR}")
        return cfg.get("robot")
    if len(names)==1:
        cfg["robot"]=names[0]
    else:
        idx=menu("Choose the robot (calibration file)", names)
        if idx is not None:
            cfg["robot"]=names[idx]
    save_config(cfg)
    ok(f"Robot: {cfg['robot']}")
    return cfg["robot"]

def run_hardware(cfg, args):
    """Run a hardware script with --port and --robot"""
    port=get_port(cfg)
    if not port:
        warn("No valid port: hardware script not started.")
        return
    robot=cfg.get("robot") or choose_robot(cfg)
    code=run([PYTHON]+args+["--port", port, "--robot", robot])
    if code not in (0, 130):
        err(f"Script exited with code {code}")
        if ask_yes("Was it a connection problem? Detect the port again", default=False):
            get_port(cfg, force_detect=True)

def pose_names():
    """Named poses accepted by hardware/sim_vs_real.py"""
    import re
    try:
        out=subprocess.run([PYTHON, "hardware/sim_vs_real.py", "-h"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60).stdout
        match=re.search(r"--poses \{([^}]*)\}", out)
        return match.group(1).split(",") if match else []
    except Exception:
        return []

CHECK_SNIPPET="""
import numpy as np
from utils.so101_utils import setup_motors, load_calibration
b = setup_motors(load_calibration('{robot}'), '{port}')
try:
    q = b.sync_read('Present_Position')
    print('Bus type :', type(b).__name__)
    for j, v in q.items():
        print(f'  {{j:<14}} {{v: .4f}}')
    arm = [v for j, v in q.items() if j != 'gripper']
    if any(abs(v) > 2 * np.pi for v in arm):
        print('NOT RADIANS: the bus is in degrees without conversion (check utils/so101_utils.py)')
    else:
        print('Readings look like radians.')
finally:
    b.disconnect()
"""

def check_connection(cfg):
    """Read the joints once and print them to check the bus and that the readings are in radians"""
    port=get_port(cfg)
    if not port:
        return
    robot=cfg.get("robot") or choose_robot(cfg)
    run([PYTHON, "-c", CHECK_SNIPPET.format(robot=robot, port=port)])

SECTIONS=[
    ("Phase 1 - Forward kinematics", [
        "[Phase 1] FK tests (pytest)",
        "[Phase 1] FK validation vs MuJoCo",
        "[Phase 1] FK check on the real arm",
        "[Phase 1] Simulation vs real arm",
    ]),
    ("Phase 2 - Jacobian and inverse kinematics", [
        "[Phase 2] Jacobian + IK tests (pytest)",
        "[Phase 2] IK on specified targets (MuJoCo)",
        "[Phase 2] IK validation, 6000 solves + figures (MuJoCo)",
        "[Phase 2] IK check on the real arm",
    ]),
    ("Phase 3 - Trajectories and robot control", [
        "[Phase 3] Trajectory + control tests (pytest)",
        "[Phase 3] Trajectory simulation, shapes + waypoints (MuJoCo)",
        "[Phase 3] Final demo in MuJoCo",
        "[Phase 3] Final demo on the real arm",
        "[Phase 3] Control GUI",
    ]),
    ("Tests and tools", [
        "All tests (pytest)",
        "Check robot connection",
        "Detect the port again",
        "Change robot (calibration file)",
        "Extract PoE",
        "Render DH frames figure",
    ]),
]

SHAPE_NAMES=["square", "rectangle", "triangle", "circle", "polygon", "star", "ellipse", "figure8", "heart", "spiral", "helix"]

def main_menu():
    """Print the menu grouped by phase and return the chosen item, 'Quit' or None"""
    items=[]
    print(f"\n{BOLD}Choose what to run{RESET}")
    for title, entries in SECTIONS:
        print(f"{CYAN}{title}{RESET}")
        for e in entries:
            items.append(e)
            label=e.split("] ", 1)[-1]
            print(f"  {len(items):2d}  {label}")
    print("   q  Quit")
    raw=input("> ").strip().lower()
    if raw in ("q", "quit", "exit"):
        return "Quit"
    if raw.isdigit() and 1<=int(raw)<=len(items):
        return items[int(raw)-1]
    return None

def viewer_python(viewer):
    """Interpreter for scripts that open the MuJoCo viewer: mjpython on macOS (required there), python elsewhere"""
    if viewer and platform.system()=="Darwin":
        mj=Path(PYTHON).with_name("mjpython")
        if mj.exists():
            return str(mj)
        found=shutil.which("mjpython")
        if found:
            return found
        warn("mjpython not found: the MuJoCo viewer may not open on macOS")
    return PYTHON

def motion_args(hw):
    """Ask what the final demo should run; returns the extra arguments or None to cancel"""
    kind=menu("Motion", [
        "interactive session: menu of shapes, text, waypoints and go-to targets",
        "one shape",
        "one text",
        "waypoints P1 -> ... -> PN",
    ])
    if kind is None:
        return None
    args=[]
    if kind==1:
        idx=menu("Shape", SHAPE_NAMES)
        if idx is None:
            return None
        args+=["--shape", SHAPE_NAMES[idx]]
    elif kind==2:
        args+=["--text", ask("Text (A-Z 0-9 - space)", "IRM")]
    elif kind==3:
        args+=["--waypoints", ask("Waypoints 'x,y,z; x,y,z; ...' [m]", "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10")]
    if kind in (1, 2):
        plane=menu("Plane", ["horizontal: table, tool 45 deg down", "vertical: wall in front, tool horizontal"])
        if plane is None:
            return None
        args+=["--plane", ("horizontal", "vertical")[plane]]
        size=input("Size [m] (side / diameter / letter height, Enter = default): ").strip()
        if size:
            args+=["--size", size]
    if kind!=0:
        vmax=input("Max TCP speed [m/s] (Enter = default 0.04): ").strip()
        if vmax:
            args+=["--vmax", vmax]
    if hw:
        if ask_yes("Plan and check only, the arm does not move (dry run)", default=False):
            args.append("--dry-run")
        if ask_yes("Disable the servo compensation (to compare)", default=False):
            args.append("--no-correction")
    return args

def main():
    os.chdir(REPO_ROOT)
    cfg=load_config()
    print(f"{BOLD}SO-101 project launcher{RESET}    (repo: {REPO_ROOT.name})")
    if cfg.get("port"):
        info(f"Saved port: {cfg['port']} robot: {cfg.get('robot', '-')}")
        
    while True:
        choice=main_menu()
        if choice is None:
            warn("Type the number of an option, or q to quit.")
            continue
        if choice=="Quit":
            break
        elif choice=="[Phase 3] Trajectory + control tests (pytest)":
            run([PYTHON, "-m", "pytest", "tests/test_trajectory.py", "tests/test_gui.py", "-v"])
        elif choice=="[Phase 3] Trajectory simulation, shapes + waypoints (MuJoCo)":
            which=menu("Run", ["all shapes + waypoints, both planes (figures for the report)", "one shape"])
            if which is None:
                continue
            args=["simulation/trajectory_sim.py"]
            view=False
            if which==1:
                idx=menu("Shape", SHAPE_NAMES+["waypoints"])
                if idx is None:
                    continue
                plane=menu("Plane", ["horizontal (table)", "vertical (wall)", "both"])
                if plane is None:
                    continue
                args+=["--shape", (SHAPE_NAMES+["waypoints"])[idx], "--plane", ("horizontal", "vertical", "both")[plane]]
            view=ask_yes("Show the MuJoCo viewer (real time, slower)", default=True)
            if view:
                args.append("--view")
            run([viewer_python(view)]+args)
            info("Results in results/data/trajectory_*_sim.csv and results/figures/trajectory_*_sim.png")
        elif choice=="[Phase 3] Final demo in MuJoCo":
            extra=motion_args(hw=False)
            if extra is None:
                continue
            view=ask_yes("Show the MuJoCo viewer", default=True)
            robot=cfg.get("robot")
            args=["hardware/trajectory_demo.py"]+extra+(["--robot", robot] if robot else [])+([] if view else ["--no-viewer"])
            run([viewer_python(view)]+args)
            info("Results in results/data/trajectory_*_sim.csv and results/data/trajectory_runs.csv")
        elif choice=="[Phase 3] Final demo on the real arm":
            warn("The arm will move: keep a hand near it. Start from the rest pose; every motion is checked and confirmed first.")
            extra=motion_args(hw=True)
            if extra is None:
                continue
            run_hardware(cfg, ["hardware/trajectory_demo.py", "--no-viewer"]+extra)
            info("Results in results/data/trajectory_*_hw.csv and results/data/trajectory_runs.csv")
        elif choice=="[Phase 3] Control GUI":
            view=ask_yes("Also open the MuJoCo 3-D viewer", default=False)
            port=cfg.get("port")
            if port:
                info(f"For the real arm: choose 'Real arm' in the GUI, port {port}, robot {cfg.get('robot', '-')}, then Connect")
            run([viewer_python(view), "gui/app.py"]+(["--viewer"] if view else []))
        elif choice=="[Phase 2] Jacobian + IK tests (pytest)":
            run([PYTHON, "-m", "pytest", "tests/test_jacobian.py", "tests/test_ik.py", "-v"])
        elif choice=="[Phase 2] IK on specified targets (MuJoCo)":
            args=["simulation/ik_targets.py", "--robot", cfg.get("robot", "jarvis")]
            if ask_yes("Show the solutions in the MuJoCo viewer"):
                args.append("--view")
            run([PYTHON]+args)
            info("Table above; data in results/data/ik_targets.csv")
        elif choice=="[Phase 2] IK validation, 6000 solves + figures (MuJoCo)":
            n=ask("Targets per set (300 = report, ~2 min)", 300)
            args=["simulation/ik_validation.py", "--n", n, "--seed", ask("Random seed", 0)]
            v=ask("Also show N solutions in the MuJoCo viewer (0 = no)", 0)
            if v!="0":
                args+=["--view", v]
            run([PYTHON]+args)
            info("Results in results/data/ik_validation*.csv, ik_singularity.csv and results/figures/ik_*.png")
        elif choice=="[Phase 2] IK check on the real arm":
            mode=menu("Mode", [
                "real: the arm moves to every target that passes checks (torque ON)",
                "dry run: IK + MuJoCo checks only, the arm never moves (no port needed)",
            ])
            if mode is None:
                continue
            plan=menu("Plan", [
                "named: predefined Cartesian targets",
                "random: random reachable targets",
            ])
            if plan is None:
                continue
            method_idx=menu("IK method", ["priority", "stacked"])
            if method_idx is None:
                continue
            args=["hardware/ik_hardware.py", "--method", ("priority", "stacked")[method_idx]]
            if plan==1:
                n=ask("Number of random targets", 5)
                seed=ask("Random seed", 0)
                args+=["--plan", "random", "--n", n, "--seed", seed]
            else:
                args+=["--plan", "named"]
            if mode==1:
                args.append("--dry-run")
                robot=cfg.get("robot") or choose_robot(cfg)
                if robot:
                    args+=["--robot", robot]
                run([PYTHON]+args)
            else:
                run_hardware(cfg, args)
        elif choice=="[Phase 1] FK tests (pytest)":
            run([PYTHON, "-m", "pytest", "tests/test_fk.py", "-v"])
        elif choice=="All tests (pytest)":
            run([PYTHON, "-m", "pytest", "tests", "-v"])
        elif choice=="[Phase 1] FK validation vs MuJoCo":
            n=ask("Number of random configurations", 2000)
            seed=ask("Random seed", 0)
            args=["simulation/fk_validation.py", "--n_random", n, "--seed", seed]
            if ask_yes("Stop through the poses in the MuJoCo viewer"):
                args.append("--view")
            run([PYTHON]+args)
        elif choice=="[Phase 1] FK check on the real arm":
            mode=menu("Mode", [
                "commanded: the arm moves to the safe poses (torque ON)",
                "passive: move the arm by hand (torque OFF, HOLD THE ARM)"
            ])
            if mode is None:
                continue
            args=["hardware/fk_hardware.py"]+(["--passive"] if mode==1 else [])
            run_hardware(cfg, args)
        elif choice=="[Phase 1] Simulation vs real arm":
            names=pose_names()
            if names:
                info(f"Available poses: {' '.join(names)}")
            raw=input("Poses to visit, space separated (Enter=default sequence): ").split()
            unknown=[p for p in raw if names and p not in names]
            if unknown:
                err(f"Unknown pose(s): {unknown}")
                continue
            args=["hardware/sim_vs_real.py"]
            if raw:
                args+=["--poses"]+raw
            if not ask_yes("Show the MuJoCo 3D viewer", default=True):
                args.append("--no-viewer")
            run_hardware(cfg, args)
        elif choice=="Check robot connection":
            check_connection(cfg)
        elif choice=="Detect the port again":
            get_port(cfg, force_detect=True)
        elif choice=="Change robot (calibration file)":
            choose_robot(cfg)
        elif choice=="Extract PoE":
            run([PYTHON]+["tools/extract_poe_params.py"])
        elif choice=="Render DH frames figure":
            view=menu("View", ["3/4 perspective", "side (orthographic)", "both"])
            if view is None:
                continue
            q=input("Joint angles q1-q5 in radians, space separated (Enter=home pose): ").split()
            if q and len(q)!=5:
                err("Give 5 values or press Enter for home pose")
                continue
            extra=["--q"]+q if q else []
            views=[[], ["--side"]] if view==2 else [[] if view==0 else ["--side"]]
            for v in views:
                run([PYTHON, "tools/render_dh_figure.py"]+v+extra)
            info("Figures saved in results/figures/ (dh_frames_render*.png and .pdf)")

    print("Quitting...")
if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nClose Menu")