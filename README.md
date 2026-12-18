# IK-based Cartesian Control System for the LeRobot SO-101

Course project for **Introduction to Robotic Manipulation** (University of Turku, 2026).
The repository contains a complete Cartesian control system for the 5-DoF SO-101 arm, from the kinematic model to the physical robot drawing shapes and text:

```
kinematic model (PoE) → Jacobian → inverse kinematics → trajectory generation → safety checks → MuJoCo / real SO-101
```

Every algorithm is validated in MuJoCo before it runs on the robot.

| | |
|---|---|
| **Team** | Flavio Migliorati (2605304), Matteo Gottardelli (2605306) |
| **Robot** | LeRobot SO-101 (follower arm, STS3215 servos), calibrations `didier` and `jarvis` |
| **Platforms** | Ubuntu 22.04+ and macOS, Python ≥ 3.12, conda environment `lerobot` |
| **Report** | `documents/Final_Report.pdf` (Phases 1–3); earlier reports in `documents/` |

---

## Table of Contents
1. [What the system does](#1-what-the-system-does)
2. [Project structure](#2-project-structure)
3. [Setup](#3-setup)
4. [How to run](#4-how-to-run)
5. [Tests](#5-tests)
6. [Results](#6-results)
7. [Configuration](#7-configuration)
8. [Work contribution](#8-work-contribution)

---

## 1. What the system does

| Component | File | Summary |
|---|---|---|
| **Forward kinematics** | `src/forward_kinematics.py` | Product of Exponentials from the MuJoCo geometry; `SO_101_fk(q)` returns the 4×4 TCP pose (`gripperframe` site). Matches MuJoCo within 0.1 µm. |
| **Jacobian** | `src/jacobian.py` | Space Jacobian from the screw axes; `tcp_jacobian(q)` returns the angular and TCP-point linear parts. |
| **Inverse kinematics** | `src/inverse_kinematics.py` | Iterative damped least squares (SVD) with adaptive damping near singularities. Tasks: `position`, `pitch` (position and tool pitch, used for drawing) and `pose`. Priority (null-space) or stacked solving, joint limits enforced as an active set in every step, backtracking and restarts. |
| **Trajectory generation** | `src/trajectory.py` | Arc-length paths (lines, arcs, curves). Shapes: square, rectangle, triangle, circle, ellipse, polygon, star, figure-8, heart, spiral, helix. Also text (single-stroke font, `src/utils/font.py`), waypoints P1→…→PN and go-to targets. Quintic time scaling with speed, acceleration and centripetal limits, warm-started IK at 50 Hz, automatic slow-down at joint-speed limits. |
| **Robot control** | `src/robot_control.py` | `check_plan` verifies a complete joint plan before anything moves: IK error, joint limits, joint speed, collisions in MuJoCo and minimum TCP height. Executors for MuJoCo (`SimExecutor`) and the real arm (`RealExecutor`, 50 Hz streaming with read-back). A servo compensator (velocity feed-forward plus integral) cancels the servo lag and gravity sag. Metrics, CSV logs and plots. |
| **Interfaces** | `run.sh`/`run.py`, `hardware/trajectory_demo.py`, `gui/` | One terminal menu for all phases, the final demo session (MuJoCo or real arm), and an interactive control GUI with live plots. |

---

[Back to top](#table-of-contents)

## 2. Project structure

```
.
├── README.md                      this file
├── requirements.txt               Python dependencies
├── setup.sh                       creates/uses the conda env `lerobot` and installs the dependencies
├── run.sh  →  run.py              terminal launcher: one menu for Phases 1–3, tests and robot tools
├── check_packages.py              verifies the installed packages
├── .robot_config.json             saved serial port and robot name (written by the launcher)
│
├── src/                           core library: everything the scripts use
│   ├── forward_kinematics.py      PoE forward kinematics            (Phase 1)
│   ├── jacobian.py                space / TCP Jacobian              (Phase 2)
│   ├── inverse_kinematics.py      DLS IK solver                     (Phase 2)
│   ├── trajectory.py              paths, time scaling, IK tracking  (Phase 3)
│   ├── robot_control.py           checks, executors, compensator    (Phase 3)
│   ├── arm.py                     real SO-101 wrapper (read / write / freeze, radians)
│   └── utils/
│       ├── constants.py           all parameters: geometry, poses, IK, trajectories, control
│       ├── limits.py              joint limits: MuJoCo ∩ calibration, with margin
│       ├── sim_checks.py          contacts and TCP height along a joint path (MuJoCo)
│       ├── font.py                single-stroke font for text writing
│       └── helper.py              damped pseudoinverse, SO(3)/SE(3) helpers
│
├── simulation/                    MuJoCo-only scripts (no robot needed)
│   ├── fk_validation.py           FK vs MuJoCo on random configurations     (Phase 1)
│   ├── ik_targets.py              IK on the specified targets                (Phase 2)
│   ├── ik_validation.py           6000 IK solves, singularity sweep, figures (Phase 2)
│   └── trajectory_sim.py          all shapes and waypoints in MuJoCo         (Phase 3)
│
├── hardware/                      scripts that drive the real arm (all have a MuJoCo or dry-run mode)
│   ├── fk_hardware.py             FK check on named poses                    (Phase 1)
│   ├── sim_vs_real.py             same trajectory in MuJoCo and on the robot (Phase 1)
│   ├── ik_hardware.py             IK targets checked in MuJoCo, then executed (Phase 2)
│   └── trajectory_demo.py         FINAL DEMO: rest → HOME → shapes/text/waypoints → HOME → rest (Phase 3)
│
├── gui/                           control GUI (Tkinter + Matplotlib), model / views / components
│   ├── app.py                     entry point
│   ├── controller.py              connects views, session and background jobs
│   ├── model/                     no Tk: coordinates, forms, session, planning/execution jobs, worker thread
│   ├── views/                     target, shapes, go-to/jog, run buttons, plots, main window
│   └── components/                reusable widgets: forms, log, status panel, buttons, plots
│
├── tests/                         pytest suite (FK, Jacobian, IK, trajectories, control, GUI model)
├── tools/                         PoE parameter extraction, DH frames figure, model viewer
├── utils/                         LeRobot / MuJoCo helpers provided with the course
├── model_files/                   MuJoCo model of the SO-101 (`scene.xml`, `so101_new_calib.xml`, meshes)
├── calibration_files/             calibration of our arms (`didier.json`, `jarvis.json`)
├── results/
│   ├── data/                      CSV of every validation and run (e.g. `trajectory_runs.csv`)
│   └── figures/                   PNG figures produced by the scripts
└── documents/                     reports of Phases 1–3, phase guides and course instructions
```

Every script in `simulation/` and `hardware/` prints its usage with `--help` and writes its results to `results/`.

[Back to top](#table-of-contents)

---

## 3. Setup

### 3.1 Requirements
- **OS**: Ubuntu 22.04+ or macOS (Windows is not supported).
- **conda** (Miniforge, Miniconda or Anaconda), with an environment named `lerobot` and **Python ≥ 3.12**.
- **Tkinter**, needed only for the GUI. It is included with conda Python; with a system Python on Ubuntu, install it with `sudo apt install python3-tk`.
- **Real arm** (optional): an assembled and calibrated SO-101 connected by USB.

[Back to top](#table-of-contents)

### 3.2 Install
```bash
git clone <repository-url>
cd Inverse-Kinematics-based-Cartesian-Control-System

conda create -n lerobot python=3.12 -y      # only the first time
chmod +x setup.sh run.sh
./setup.sh                                   # activates `lerobot`, installs requirements.txt, checks the packages
```
If `setup.sh` fails, install the packages by hand and check them:
```bash
conda activate lerobot
pip install -r requirements.txt
python check_packages.py
```

[Back to top](#table-of-contents)

### 3.3 Connect the real arm (optional)
1. Plug the arm into USB and power the servos.
2. Run `./run.sh` and choose **16 Detect the port again**. Then choose **17 Change robot** and select your calibration file from `calibration_files/`. Both are saved in `.robot_config.json` and reused automatically.
3. Choose **15 Check robot connection**. It reads the joints once and checks that they are in radians.
4. If the calibration file of your arm is not in `calibration_files/`, copy it there (LeRobot calibration JSON) and select it in step 2.

Platform notes:
- **Linux**: the port is usually `/dev/ttyACM0`. If you get *permission denied*, run `sudo usermod -aG dialout $USER`, then log out and in again.
- **macOS**: the port is usually `/dev/cu.usbmodem…`. The MuJoCo 3-D viewer needs `mjpython` (installed with `mujoco`). `./run.sh` uses it automatically; when you run a script directly, start it with `mjpython`, for example `mjpython hardware/trajectory_demo.py`, or pass `--no-viewer`.

[Back to top](#table-of-contents)

---

## 4. How to run

Always activate the environment and work from the repository root:
```bash
conda activate lerobot
```

[Back to top](#table-of-contents)

### 4.1 Terminal launcher (everything in one menu)
```bash
./run.sh
```
`run.sh` activates `lerobot` and opens the menu of `run.py`. The options are ordered by phase, so going through them from top to bottom repeats the development of the project. Type the number of an option, or `q` to quit. Pressing Enter keeps the default values.

| # | Option | Runs | Output |
|---:|---|---|---|
| | **Phase 1: forward kinematics** | | |
| 1 | FK tests | `pytest tests/test_fk.py` | terminal |
| 2 | FK validation vs MuJoCo | `simulation/fk_validation.py` (number of configurations, seed, optional viewer) | `results/data/fk_val*.csv`, `results/figures/fk_*.png` |
| 3 | FK check on the real arm | `hardware/fk_hardware.py`: *commanded* (moves to safe poses) or *passive* (torque off, move it by hand) | `results/data/fk_hardware.csv` |
| 4 | Simulation vs real arm | `hardware/sim_vs_real.py`: the same trajectory in MuJoCo and on the robot | `results/data/sim_vs_real.csv`, figures |
| | **Phase 2: Jacobian and inverse kinematics** | | |
| 5 | Jacobian + IK tests | `pytest tests/test_jacobian.py tests/test_ik.py` | terminal |
| 6 | IK on specified targets | `simulation/ik_targets.py` (optional viewer) | `results/data/ik_targets.csv` |
| 7 | IK validation | `simulation/ik_validation.py`: 6000 solves and a singularity sweep (≈ 2 min) | `results/data/ik_validation*.csv`, `results/figures/ik_*.png` |
| 8 | IK check on the real arm | `hardware/ik_hardware.py`: real or dry run, named or random targets, priority or stacked | `results/data/ik_hardware.csv` |
| | **Phase 3: trajectories and robot control** | | |
| 9 | Trajectory + control tests | `pytest tests/test_trajectory.py tests/test_gui.py` | terminal |
| 10 | Trajectory simulation | `simulation/trajectory_sim.py`: all shapes and waypoints, or one shape and plane; MuJoCo viewer on by default | `results/data/trajectory_*_sim.csv`, `results/figures/trajectory_*_sim.png` |
| 11 | Final demo in MuJoCo | `hardware/trajectory_demo.py`: interactive session, or one shape / text / waypoints with plane, size and speed | `results/data/trajectory_*_sim.csv`, `trajectory_runs.csv` |
| 12 | Final demo on the real arm | the same with the saved port and robot; asks for dry run and for servo compensation on/off | `results/data/trajectory_*_hw.csv`, `trajectory_runs.csv` |
| 13 | Control GUI | `gui/app.py` (optional MuJoCo viewer) | live plots, saved runs |
| | **Tests and tools** | | |
| 14 | All tests | `pytest tests` | terminal |
| 15 | Check robot connection | reads the joints once and checks they are in radians | terminal |
| 16 | Detect the port again | unplug/replug procedure | `.robot_config.json` |
| 17 | Change robot | selects the calibration file in `calibration_files/` | `.robot_config.json` |
| 18 | Extract PoE | screw axes and home pose from the MuJoCo model | terminal |
| 19 | Render DH frames figure | SO-101 with its DH frames (3/4 or side view, any `q`) | `results/figures/dh_frames_render*` |

Notes:
- **Hardware options (3, 4, 8, 12)** pass the saved `--port` and `--robot` automatically. The first time they run the port detection.
- **Options that open the MuJoCo viewer** use `mjpython` on macOS automatically.

The next sections give the same Phase 3 commands without the menu.

[Back to top](#table-of-contents)

### 4.2 Phase 3: trajectories in simulation
```bash
python simulation/trajectory_sim.py                                   # all shapes + waypoints, both planes
python simulation/trajectory_sim.py --shape circle --plane vertical
python simulation/trajectory_sim.py --shape square --view             # with the MuJoCo viewer
```
Output: `results/data/trajectory_<name>_sim.csv`, `trajectory_sim_summary.csv` and the figures `results/figures/trajectory_*_sim.png`.

[Back to top](#table-of-contents)

### 4.3 Phase 3: final demo (MuJoCo or real arm)
`hardware/trajectory_demo.py` runs a complete session: **start (rest) pose → HOME → motions → HOME → rest**. Every motion is planned, checked (`check_plan`) and confirmed before it runs. Without `--port` it runs in MuJoCo.

```bash
# MuJoCo, interactive menu (shapes, text, waypoints, go-to)
python hardware/trajectory_demo.py

# plan + checks only, nothing moves
python hardware/trajectory_demo.py --shape square --dry-run

# real arm, interactive menu
python hardware/trajectory_demo.py --port /dev/ttyACM0 --robot didier

# real arm, single motions
python hardware/trajectory_demo.py --port /dev/ttyACM0 --shape circle --size 0.04            # small first test
python hardware/trajectory_demo.py --port /dev/ttyACM0 --shape triangle --plane vertical --size 0.25
python hardware/trajectory_demo.py --port /dev/ttyACM0 --text IRM --size 0.04
python hardware/trajectory_demo.py --port /dev/ttyACM0 --waypoints "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10"
```

Main options (see `--help`):

| Option | Meaning |
|---|---|
| `--shape` | Shape to draw: `square`, `rectangle`, `triangle`, `circle`, `polygon`, `star`, `ellipse`, `figure8`, `heart`, `spiral`, `helix`. |
| `--text`, `--waypoints` | Text to write, or Cartesian waypoints in metres (`"x,y,z; x,y,z; …"`). |
| `--plane horizontal\|vertical` | Drawing plane: the table (tool 45° down) or a wall in front of the arm (tool horizontal). |
| `--size`, `--centre`, `--z`, `--pitch`, `--sides` | Shape geometry, in metres and degrees. |
| `--vmax`, `--dwell`, `--tol` | Maximum TCP speed [m/s], stop at corners [s], corner-reached tolerance [mm]. |
| `--dry-run` | Plan and check only; the arm never moves. |
| `--no-correction` | Real arm: send the planned joints without servo compensation. |
| `--no-viewer` | Do not open the MuJoCo viewer. |

Output: `results/data/trajectory_<name>_<sim|hw>.csv` with planned, measured and sent joints and TCP errors. Also `results/figures/trajectory_<name>_<sim|hw>.png` and one row per run in `results/data/trajectory_runs.csv`.

[Back to top](#table-of-contents)

### 4.4 Phase 3: control GUI
```bash
python gui/app.py              # MuJoCo target
python gui/app.py --viewer     # also open the MuJoCo 3-D viewer (macOS: mjpython gui/app.py --viewer)
```
1. Choose the target: **MuJoCo simulation**, or **Real arm** (enter the port and robot, then press *Connect*).
2. Press **Home** first. The arm leaves the rest pose through HOME.
3. **Shapes / text / waypoints** tab: set the parameters, then **Plan**. The five checks appear in the log, and **Run** is enabled only if all of them pass.
4. **Go to / Jog** tab: Cartesian targets in mm relative to the pan foot, or small jogs along x, y, z and pitch.
5. The 3-D view, the drawing plane and the tracking error update live. Shape runs are saved like the demo runs.
6. Press **Rest** before quitting the real arm. On close the GUI asks you to hold the arm before it releases the torque.

![GUI Interface](gui/gui.png)

### 4.5 Safety on the real arm
- Start with `--dry-run`, then a small shape (`--size 0.04`), and keep a hand near the arm.
- Nothing moves unless every check passes. Plans that leave the joint limits, exceed 1 rad/s, touch the table or come closer than 20 mm to it are rejected.
- `Ctrl+C` (terminal) or **Stop** (GUI) stops the motion and holds the current pose.
- Return to the rest pose through HOME before switching off. When the torque is released, the arm falls.

[Back to top](#table-of-contents)

---

## 5. Tests
```bash
python -m pytest tests -q          # or ./run.sh → 14 (per phase: 1, 5, 9)
```
243 tests cover:
- FK against MuJoCo;
- the Jacobian against finite differences and `mj_jacSite`;
- IK on all tasks, the joint limits, singularities and restarts;
- trajectory planning and time scaling;
- plan checks, executors and the servo compensator, with a fake arm;
- the GUI model.

None of them needs the robot. `tests/testing_code_for_mujoco_simulation.py` is the course's example and is not part of the suite.

[Back to top](#table-of-contents)

---

## 6. Results

The CSV and figures in `results/` come from the runs reported in `documents/Final_Report.pdf`.

| Check | Result |
|---|---|
| FK vs MuJoCo (2000 random configurations) | < 0.1 µm, < 0.1 µrad |
| IK, specified reachable targets | all converged, ≤ 0.026 mm |
| IK validation, workspace targets (priority method) | 98.7–100 % success, median error 7–13 µm, 2–3 iterations warm-started |
| Trajectory IK on every executed plan | planned TCP error ≤ 1 µm |
| Same plans replayed in MuJoCo | 0.19–0.43 mm RMS tracking |
| Real SO-101, all shapes 80–300 mm with compensation | every corner reached, 1.1–2.2 mm tracking RMS, 1.0–1.7 mm path RMS |
| Real SO-101 without compensation | 5.7–7.1 mm RMS, 1 of 4 corners reached |

[Back to top](#table-of-contents)

---

## 7. Configuration

All the parameters are in `src/utils/constants.py`:
- **Geometry and poses**: PoE screw axes, `HOME_POSE_DEG` (L pose), `REST_POSE_DEG`.
- **IK**: tolerances, damping, iterations, restarts, joint-limit margin.
- **Trajectories**: `TRAJ_V_MAX` (40 mm/s), `TRAJ_A_MAX`, `TRAJ_DWELL`, `TRAJ_JOINT_V_MAX`; shape defaults `SHAPE_*` and `PEN_LIFT`.
- **Control**: `LOOP_HZ` (50 Hz), `Z_SAFE`; servo compensator `TRAJ_FF_TAU`, `TRAJ_KI`, `TRAJ_ERR_TAU`, `TRAJ_I_MAX_DEG`.

The joint limits combine the MuJoCo model with the selected calibration file (`src/utils/limits.py`).

[Back to top](#table-of-contents)

---

## 8. Work contribution

Both members worked on every phase, reviewed each other's code and ran the experiments together on the arms (`didier`, `jarvis`).

| Area | Files | Flavio Migliorati | Matteo Gottardelli |
|---|---|:---:|:---:|
| Phase 1: FK model and validation | `src/forward_kinematics.py`, `simulation/fk_validation.py`, `hardware/fk_hardware.py`, `hardware/sim_vs_real.py`, `tools/` | ✔ | ✔ |
| Phase 2: Jacobian, IK, validation | `src/jacobian.py`, `src/inverse_kinematics.py`, `simulation/ik_*.py`, `hardware/ik_hardware.py` | ✔ | ✔ |
| Trajectory generation | `src/trajectory.py` | ✔ | |
| Trajectory simulation | `simulation/trajectory_sim.py` | ✔ | |
| Robot control, safety checks, servo compensation | `src/robot_control.py`, `src/utils/sim_checks.py` | | ✔ |
| Final demo | `hardware/trajectory_demo.py` | | ✔ |
| Control GUI | `gui/` | | ✔ |
| Launcher and documentation | `run.py`, `run.sh`, `setup.sh`, `README.md` | | ✔ |
| Shared parameters and tests | `src/utils/constants.py`, `tests/` | ✔ | ✔ |
| Experiments, results and reports | `results/`, `documents/` | ✔ | ✔ |

[Back to top](#table-of-contents)

---

## Contacts
- **Matteo Gottardelli** - University of Trento and University of Turku - Email: [matteogottardelli@gmail.com](mailto:name.surname@email.com) - [GitHub](https://github.com/Gotta003)
- **Flavio Migliorati** - Politecnico of Milan and University of Turku - Email: [flavio.migliorati@mail.polimi.it](mailto:name.surname@email.com) - [GitHub](https://github.com/FlavioMiglio)

[Back to top](#table-of-contents)