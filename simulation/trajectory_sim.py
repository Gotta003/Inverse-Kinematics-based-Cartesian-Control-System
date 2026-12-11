"""
trajectory_sim.py - MuJoCo validation of Cartesian trajectory shapes and waypoints.

Outputs:
    results/data/trajectory_<name>_sim.csv          per-shape planned and measured samples
    results/data/trajectory_sim_summary.csv         one summary row per simulated motion
    results/figures/trajectory_<name>_sim.png       per-shape 2x2 figure
    results/figures/trajectory_shapes_sim.png       desired vs MuJoCo TCP gallery in drawing plane
    results/figures/trajectory_errors_sim.png       tracking and path error over time
    results/figures/trajectory_profile_sim.png      TCP speed profile and joint angles/speeds

Run:
    python simulation/trajectory_sim.py
    python simulation/trajectory_sim.py --shape square --view
    python simulation/trajectory_sim.py --shape circle --plane vertical
"""

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.robot_control import (
    DATA_DIR,
    DT,
    FIG_DIR,
    HOME,
    SimExecutor,
    all_passed,
    check_plan,
    metrics,
    plot_run,
    print_checks,
    save_run,
)
from src.trajectory import PLANES, SHAPES, MotionSpec, plan_motion
from src.utils.constants import (
    JOINT_NAMES,
    REACH_TOL,
    SHAPE_SIZE,
    TRAJ_DWELL,
    TRAJ_JOINT_V_MAX,
    TRAJ_V_MAX,
)
from src.utils.limits import inv_kin_limits

DEFAULT_WAYPOINTS = "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10"
SUMMARY_CSV = DATA_DIR / "trajectory_sim_summary.csv"


def build_specs(args):
    """Build the list of MotionSpec objects to validate in MuJoCo."""
    common = dict(size=args.size, v_max=args.vmax, dwell=args.dwell)
    if args.shape == "waypoints":
        return [MotionSpec(kind="waypoints", waypoints=args.waypoints, v_max=args.vmax, dwell=args.dwell)]
    if args.shape is not None:
        planes = PLANES if args.plane == "both" else ("horizontal" if args.plane is None else args.plane,)
        return [MotionSpec(kind=args.shape, plane=pl, **common) for pl in planes]

    planes = PLANES if args.plane in (None, "both") else (args.plane,)
    specs = [MotionSpec(kind=kind, plane=pl, **common) for pl in planes for kind in SHAPES]
    if args.plane in (None, "both"):
        specs.append(MotionSpec(kind="waypoints", waypoints=args.waypoints, v_max=args.vmax, dwell=args.dwell))
    return specs


def desired_tcp_speeds(motion_plan, n):
    """Desired Cartesian speed [m/s] along the path samples of motion_plan.plan."""
    plan = motion_plan.plan
    traj = motion_plan.path.traj
    on = plan.seg[:n] >= 0
    v_des = np.full(n, np.nan)
    for k in np.where(on)[0]:
        t_loc = float(np.clip(plan.t[k] - motion_plan.t_path0, 0.0, traj.duration))
        v_des[k] = float(np.linalg.norm(traj.sample(t_loc)[1]))
    return v_des


def measured_tcp_speeds(plan, tcp):
    """Measured Cartesian speed [m/s] from finite differences on the path samples."""
    n = len(tcp)
    on = plan.seg[:n] >= 0
    v_meas = np.full(n, np.nan)
    if n > 1:
        step_v = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / DT
        both_on = on[1:] & on[:-1]
        v_meas[1:] = np.where(both_on, step_v, np.nan)
    on_idx = np.where(on)[0]
    if len(on_idx):
        v_meas[on_idx[0]] = 0.0
    return v_meas


def simulate_motion(spec, ex, q_home, limits, tol):
    """Plan, check, execute in MuJoCo, save per-shape CSV/figure, and return summary + run data."""
    mp = plan_motion(spec, q_home, q_home, limits=limits)
    plane_label = "3d" if spec.kind == "waypoints" else spec.plane

    if mp.plan is None:
        print(f"[FAIL] {spec.name}: {'; '.join(mp.problems)}")
        row = {
            "shape": spec.name,
            "kind": spec.kind,
            "plane": plane_label,
            "length_cm": float("nan"),
            "duration_s": float("nan"),
            "retime": float("nan"),
            "max_tcp_speed_mm_s": float("nan"),
            "des_tcp_speed_mm_s": float("nan"),
            "ik_err_max_mm": float("nan"),
            "track_rms_mm": float("nan"),
            "track_max_mm": float("nan"),
            "path_rms_mm": float("nan"),
            "path_max_mm": float("nan"),
            "corner_err_max_mm": float("nan"),
            "reached": "0/0",
            "contacts": "none",
            "checks": "FAIL",
        }
        return row, None

    checks, notes = check_plan(mp.plan, q_home, ex.gripper, limits=limits)
    checks_ok = bool(mp.ok and all_passed(checks))
    traj = mp.path.traj
    length_cm = float(traj.length) * 100.0
    duration_s = float(mp.path.duration)
    ik_err_max_mm = float(mp.path.ik_err.max()) * 1000.0
    v_des_all = desired_tcp_speeds(mp, len(mp.plan.t))
    vmax_des_mm_s = float(np.nanmax(v_des_all)) * 1000.0 if np.any(~np.isnan(v_des_all)) else 0.0

    if not checks_ok:
        print(f"\n[FAIL] {spec.name} ({spec.describe()}) failed pre-execution checks:")
        print_checks(checks, notes)
        row = {
            "shape": spec.name,
            "kind": spec.kind,
            "plane": plane_label,
            "length_cm": round(length_cm, 2),
            "duration_s": round(duration_s, 2),
            "retime": round(float(mp.path.retime), 2),
            "max_tcp_speed_mm_s": float("nan"),
            "des_tcp_speed_mm_s": round(vmax_des_mm_s, 2),
            "ik_err_max_mm": round(ik_err_max_mm, 5),
            "track_rms_mm": float("nan"),
            "track_max_mm": float("nan"),
            "path_rms_mm": float("nan"),
            "path_max_mm": float("nan"),
            "corner_err_max_mm": float("nan"),
            "reached": f"0/{len(traj.targets())}",
            "contacts": "none",
            "checks": "FAIL",
        }
        return row, None

    ex.reset(q_home)
    had_viewer = ex.viewer is not None
    stop_fn = (lambda: ex.viewer is None or not ex.viewer.is_running()) if had_viewer else None
    meas, seen = ex.run(mp.plan, stop=stop_fn)

    m_row, ev = metrics(mp, meas, seen, tol=tol)
    tcp = ev[0]
    v_meas = measured_tcp_speeds(mp.plan, tcp)
    vmax_meas_mm_s = float(np.nanmax(v_meas)) * 1000.0 if np.any(~np.isnan(v_meas)) else 0.0

    run_name = f"{spec.name}_sim"
    save_run(run_name, mp, meas, ev)
    plot_run(run_name, mp, meas, ev, where="MuJoCo")

    complete = len(meas) == len(mp.plan.q)
    status = "PASS" if (checks_ok and not seen and complete) else "FAIL"
    row = {
        "shape": spec.name,
        "kind": spec.kind,
        "plane": plane_label,
        "length_cm": round(length_cm, 2),
        "duration_s": round(duration_s, 2),
        "retime": round(float(mp.path.retime), 2),
        "max_tcp_speed_mm_s": round(vmax_meas_mm_s, 2),
        "des_tcp_speed_mm_s": round(vmax_des_mm_s, 2),
        "ik_err_max_mm": round(ik_err_max_mm, 5),
        "track_rms_mm": m_row["track_rms_mm"],
        "track_max_mm": m_row["track_max_mm"],
        "path_rms_mm": m_row["path_rms_mm"],
        "path_max_mm": m_row["path_max_mm"],
        "corner_err_max_mm": m_row["corner_err_max_mm"],
        "reached": m_row["reached"],
        "contacts": m_row["contacts"],
        "checks": status,
    }
    return row, (mp, meas, ev, row)


def save_summary_csv(rows, path=SUMMARY_CSV):
    """Write summary rows to CSV."""
    if not rows:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_summary_table(rows):
    """Print the summary table of all simulated shapes."""
    hdr = (
        f"\n{'shape':20s} {'len [cm]':>8s} {'T [s]':>7s} {'vmax [mm/s]':>11s} "
        f"{'IK max [mm]':>11s} {'track RMS/max [mm]':>19s} {'path RMS/max [mm]':>18s} "
        f"{'reached':>8s} {'checks':>6s}"
    )
    print(hdr)
    print("-" * (len(hdr) - 1))
    for r in rows:
        track_str = f"{r['track_rms_mm']:6.3f} / {r['track_max_mm']:6.3f}"
        path_str = f"{r['path_rms_mm']:6.3f} / {r['path_max_mm']:6.3f}"
        print(
            f"{r['shape']:20s} {r['length_cm']:8.2f} {r['duration_s']:7.2f} "
            f"{r['max_tcp_speed_mm_s']:11.2f} {r['ik_err_max_mm']:11.5f} "
            f"{track_str:>19s} {path_str:>18s} {r['reached']:>8s} {r['checks']:>6s}"
        )
    n_pass = sum(r["checks"] == "PASS" for r in rows)
    print(f"\n{n_pass}/{len(rows)} motions passed all checks and executed cleanly in MuJoCo.")


def plot_shapes_gallery(runs, path):
    """Gallery of desired path vs MuJoCo TCP in the drawing plane (one panel per shape)."""
    if not runs:
        return None
    n_runs = len(runs)
    ncols = min(6, n_runs)
    nrows = int(np.ceil(n_runs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.2 * nrows), squeeze=False)
    flat_axes = axes.ravel()

    for idx, (mp, meas, ev, row) in enumerate(runs):
        ax = flat_axes[idx]
        tcp, _, _, target_rows = ev
        plan = mp.plan
        traj = mp.path.traj
        n = len(meas)
        on = plan.seg[:n] >= 0
        vertical = mp.spec.plane == "vertical" and mp.spec.kind != "waypoints"
        ix, iy = (1, 2) if vertical else (1, 0)

        for k, sg in enumerate(traj.segments):
            pts = np.array([sg.piece.at(l)[0] for l in np.linspace(0.0, sg.piece.length, 80)])
            ax.plot(
                pts[:, ix] * 1000.0,
                pts[:, iy] * 1000.0,
                color="0.65",
                lw=2.8 if sg.pen else 1.0,
                ls="-" if sg.pen else "--",
                label="desired path" if (idx == 0 and k == 0) else None,
            )
        ax.plot(
            tcp[on, ix] * 1000.0,
            tcp[on, iy] * 1000.0,
            color="C0",
            lw=1.2,
            label="MuJoCo TCP" if idx == 0 else None,
        )
        for j, (label, p, _, ok) in enumerate(target_rows):
            if label not in ("pen_up", "travel", "pen_down"):
                ax.plot(
                    p[ix] * 1000.0,
                    p[iy] * 1000.0,
                    "o",
                    color="C2" if ok else "C3",
                    ms=4,
                    label="target reached" if (idx == 0 and j == 0) else None,
                )

        ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.margins(0.14)
        ax.grid(alpha=0.25)
        plane_tag = "vert" if vertical else ("3D top" if mp.spec.kind == "waypoints" else "horiz")
        ax.set_title(f"{mp.spec.kind} ({plane_tag})\npath RMS {row['path_rms_mm']:.2f} mm", fontsize=9)
        ax.set_xlabel("y [mm]", fontsize=8)
        ax.set_ylabel("z [mm]" if vertical else "x [mm]", fontsize=8)
        ax.tick_params(labelsize=7)

    for idx in range(n_runs, len(flat_axes)):
        flat_axes[idx].set_visible(False)

    fig.suptitle("Desired vs MuJoCo TCP in the drawing plane", fontsize=13, y=0.992)
    handles, labels = flat_axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.968),
            ncol=len(handles),
            fontsize=9,
            frameon=True,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_errors_time(runs, path):
    """Plot tracking and path error over time along the Cartesian path."""
    if not runs:
        return None
    horiz = [r for r in runs if not (r[0].spec.plane == "vertical" and r[0].spec.kind != "waypoints")]
    vert = [r for r in runs if r[0].spec.plane == "vertical" and r[0].spec.kind != "waypoints"]
    groups = [(title, grp) for title, grp in (("Horizontal plane (+ waypoints)", horiz), ("Vertical plane", vert)) if grp]

    ncols = len(groups)
    fig, axes = plt.subplots(2, ncols, figsize=(6.2 * ncols, 6.2), sharex="col", sharey="row", squeeze=False)
    cmap = plt.get_cmap("tab20")

    for col, (title, grp) in enumerate(groups):
        ax_tr, ax_pa = axes[0, col], axes[1, col]
        for i, (mp, meas, ev, _) in enumerate(grp):
            _, track, to_path, _ = ev
            n = len(meas)
            on = mp.plan.seg[:n] >= 0
            t_path = mp.plan.t[:n][on] - mp.t_path0
            color = cmap(i % 20)
            lbl = mp.spec.kind
            ax_tr.plot(t_path, track[on] * 1000.0, lw=1.1, color=color, label=lbl)
            ax_pa.plot(t_path, to_path[on] * 1000.0, lw=1.1, color=color, label=lbl)

        ax_tr.set_title(f"{title} - tracking error", fontsize=10)
        ax_pa.set_title(f"{title} - path error", fontsize=10)
        ax_pa.set_xlabel("path time t [s]")
        ax_tr.grid(alpha=0.3)
        ax_pa.grid(alpha=0.3)
        ax_tr.legend(fontsize=7, ncol=2 if len(grp) > 6 else 1, loc="upper right")

    axes[0, 0].set_ylabel("tracking |TCP - desired(t)| [mm]")
    axes[1, 0].set_ylabel("path |TCP - closest path point| [mm]")
    fig.suptitle("MuJoCo Cartesian tracking and path errors over time", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_profile(runs, path):
    """Plot TCP speed profile, joint angles, and joint speeds of one representative shape."""
    if not runs:
        return None
    chosen = next((r for r in runs if r[0].spec.name == "square"), runs[0])
    mp, meas, ev, _ = chosen
    tcp = ev[0]
    plan = mp.plan
    n = len(meas)
    t = plan.t[:n]
    on = plan.seg[:n] >= 0
    on_idx = np.where(on)[0]
    t_p0 = float(t[on_idx[0]]) if len(on_idx) else 0.0
    t_p1 = float(t[on_idx[-1]]) if len(on_idx) else float(t[-1])

    v_des = desired_tcp_speeds(mp, n)
    v_meas = measured_tcp_speeds(plan, tcp)

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True)

    # 1) TCP speed profile
    ax = axes[0]
    ax.plot(t, v_des * 1000.0, lw=2.0, color="C0", label="desired (quintic)")
    ax.plot(t, v_meas * 1000.0, lw=1.2, ls="--", color="C1", label="MuJoCo measured")
    ax.axhline(mp.spec.v_max * 1000.0, color="0.4", ls=":", lw=1.0, label=f"v_max ({mp.spec.v_max * 1000:.0f} mm/s)")
    ax.set_ylabel("TCP speed [mm/s]")
    ax.set_title("TCP speed profile along the Cartesian path")
    ax.legend(fontsize=8, loc="upper right")

    # 2) Joint angles (commanded vs measured)
    ax = axes[1]
    for j, jname in enumerate(JOINT_NAMES):
        ax.plot(t, np.degrees(plan.q[:n, j]), color=f"C{j}", lw=1.3, label=jname)
        ax.plot(t, np.degrees(meas[:, j]), color=f"C{j}", lw=0.9, ls="--", alpha=0.8)
    ax.plot([], [], color="0.3", lw=1.3, label="cmd (solid) / meas (dashed)")
    ax.set_ylabel("joint angle [deg]")
    ax.set_title("Joint angles (grey shading: approach and return transitions)")
    ax.legend(fontsize=7, ncol=3, loc="upper right")

    # 3) Joint speeds
    ax = axes[2]
    if n > 1:
        qd_meas = np.diff(meas, axis=0) / DT
        for j, jname in enumerate(JOINT_NAMES):
            ax.plot(t[1:], qd_meas[:, j], color=f"C{j}", lw=1.1, label=jname)
    ax.axhline(TRAJ_JOINT_V_MAX, color="0.4", ls=":", lw=1.0, label=f"limit (±{TRAJ_JOINT_V_MAX:.1f} rad/s)")
    ax.axhline(-TRAJ_JOINT_V_MAX, color="0.4", ls=":", lw=1.0)
    ax.set_ylabel("joint speed [rad/s]")
    ax.set_xlabel("t [s]")
    ax.set_title("Measured joint speeds in MuJoCo")
    ax.legend(fontsize=7, ncol=3, loc="upper right")

    for ax in axes:
        if t_p0 > t[0]:
            ax.axvspan(t[0], t_p0, color="0.92", zorder=0)
        if t[-1] > t_p1:
            ax.axvspan(t_p1, t[-1], color="0.92", zorder=0)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Trajectory profile in MuJoCo - {mp.spec.describe()}", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def parse_args(argv=None):
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", choices=list(SHAPES) + ["waypoints"], default=None, help="run only this shape (default: all shapes + waypoints)")
    p.add_argument("--plane", choices=list(PLANES) + ["both"], default=None, help="drawing plane (default: both when running all, horizontal with --shape)")
    p.add_argument("--size", type=float, default=SHAPE_SIZE, help="shape size [m] (default: SHAPE_SIZE)")
    p.add_argument("--waypoints", default=DEFAULT_WAYPOINTS, help="waypoints 'x,y,z; x,y,z; ...' [m]")
    p.add_argument("--vmax", type=float, default=TRAJ_V_MAX, help="max TCP speed [m/s]")
    p.add_argument("--dwell", type=float, default=TRAJ_DWELL, help="dwell time at corners/waypoints [s]")
    p.add_argument("--tol", type=float, default=REACH_TOL * 1000.0, help="corner reached tolerance [mm]")
    p.add_argument("--robot", default="jarvis", help="calibration file for joint limits ('none' for MuJoCo limits)")
    p.add_argument("--view", action="store_true", help="watch the motions in the MuJoCo viewer")
    return p.parse_args(argv)


def load_limits(robot):
    """Load joint limits for robot calibration, falling back to MuJoCo limits if missing."""
    if robot is None or str(robot).lower() == "none":
        return inv_kin_limits(None)
    try:
        return inv_kin_limits(robot)
    except FileNotFoundError:
        print(f"[WARN] calibration_files/{robot}.json not found: using MuJoCo model limits")
        return inv_kin_limits(None)


def main(argv=None):
    """Plan, check, and simulate all selected shapes in MuJoCo; save CSVs and figures."""
    args = parse_args(argv)
    limits = load_limits(args.robot)
    specs = build_specs(args)
    tol_m = args.tol / 1000.0

    ex = SimExecutor(HOME, viewer=args.view, realtime=args.view)
    viewer_opened = ex.viewer is not None
    summary_rows = []
    runs = []
    try:
        for spec in specs:
            row, run_data = simulate_motion(spec, ex, HOME, limits, tol_m)
            summary_rows.append(row)
            if run_data is not None:
                runs.append(run_data)
            if viewer_opened and (ex.viewer is None or not ex.viewer.is_running()):
                break
    finally:
        ex.close()

    print_summary_table(summary_rows)
    csv_path = save_summary_csv(summary_rows)
    gallery_path = plot_shapes_gallery(runs, FIG_DIR / "trajectory_shapes_sim.png")
    errors_path = plot_errors_time(runs, FIG_DIR / "trajectory_errors_sim.png")
    profile_path = plot_profile(runs, FIG_DIR / "trajectory_profile_sim.png")

    print(f"Saved summary CSV: {csv_path}")
    if runs:
        print(f"Saved figures:     {gallery_path}, {errors_path}, {profile_path}")
    return summary_rows


if __name__ == "__main__":
    main()
