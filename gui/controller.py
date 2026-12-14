"""
controller.py
Controller of the control GUI, which receives the events of the views, turns forms into jbs (gui/model/jobs.py) run by the background worker and shows the results. No robot logic inside it
"""
from tkinter import messagebox
import numpy as np
from src import trajectory
from src.trajectory import SHAPES
from .model import jobs
from .model.session import Session
from .model.worker import Worker
from .views.main_window import MainWindow
from .model.forms import Defaults, plane_defaults_mm, format_point_mm, FormError, GotoForm
from .model.coords import tcp_pose, rel

KINDS=list(SHAPES)+(["text"] if hasattr(trajectory, "text_path") else [])+["waypoints"]
REFRESH_MS=100

class Controller:
    """Connects views, state and background jobs"""
    def __init__(self, root, viewer=False, session=None):
        self.root=root
        self.session=session or Session(viewer=viewer)
        self.worker=Worker()
        self.window=MainWindow(root, self, KINDS, Defaults(), viewer=self.session.sim.viewer is not None)
        self.log=self.window.log
        self.log.say("Ready. Coordinates in mm rellative to pan foot (x forward, y left, z up). The arm is at rest post: press Home, then plan a motion, check it, Run.", "head")
        self.window.plots.show_arm(self.session.q())
        self._refresh_state()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(REFRESH_MS, self._tick)
    
    def _refresh_state(self):
        """Status panel and buttons"""
        self.window.status.show(self.session.snapshot())
        p=self.session.pending
        self.window.run.set_state(self.worker.busy, p is not None and p.ok)
    
    def on_target(self, name):
        """MuJoCo on real arm"""
        msg=self.session.set_target(name)
        if msg:
            self.log.say(msg, "bad")
        self.window.target.set_target(self.session.target)
        self.window.plots.show_arm(self.session.q())
        self._refresh_state()
    
    def on_connect(self, port, robot):
        """Connect to real arm"""
        if self.worker.busy or self.session.real is not None:
            return
        try:
            self.session.connect_real(port, robot)
        except Exception as e:
            self.log.say(f"[real arm] could not connect: {e}", "bad")
            return
        self.window.target.set_connected(True)
        self.window.target.set_target("real")
        self.log.say(f"Connected to {robot} on {port}: plans now start from the real pose. Press Home first; Rest before quitting.", "ok")
        self.window.plots.show_arm(self.session.q())
        self._refresh_state()
    
    def on_viewer(self, show):
        """Open/close MuJoCo 3D"""
        try:
            if show:
                self.session.sim.open_viewer()
            else:
                self.session.sim.close()
        except Exception as e:
            self.log.say(f"[viewer] {e}", "bad")
            self.window.target.set_viewer(False)
    
    def on_plane(self, plane):
        """Plane changed: default centre and pitch of plane"""
        self.window.shapes.set_values(plane_defaults_mm(plane))
    
    def _submit(self, name, label, fn, *args):
        """Start a background job"""
        if self.worker.busy:
            return False
        if name=="plan":
            self.session.pending=None
            self.log.say(f"\nPlanning {label} ...", "head")
        if not self.worker.submit(name, fn, *args):
            return False
        self.root.config(cursor="watch" if name=="plan" else "")
        self._refresh_state()
        return True
    
    def on_run(self):
        """Execute pending plan on selected target"""
        r=self.session.pending
        if self.worker.busy or r is None or not r.ok:
            return
        if not self.session.plan_is_current(r.plan):
            self.log.say("The arm moved since this plan was made: plan again", "bad")
            self.session.pending=None
            self._refresh_state()
            return
        if self.session.hardware and not messagebox.askokcancel("Real arm", f"Run on the real arm?\n{r.label}\n{r.plan.duration:.1f} s"):
            return
        self.session.sim.realtime=self.window.run.options()["realtime"]
        self.window.plots.start_run(r.plan, r.motion)
        where="the real arm" if self.session.hardware else "MuJoCo"
        self.log.say(f"Running {r.label} ({r.plan.duration:.1f} s) on {where} ...", "head")
        self._submit("run", r.label, jobs.execute, self.session.executor, r, self.worker.on_sample, self.worker.stop_requested)
    
    def on_stop(self):
        """Stop running motion"""
        self.worker.request_stop()
        self.log.say("Stop requested.", "bad")
    
    def on_home(self):
        """Move to HOME"""
        self._submit("plan", "HOME", jobs.plan_home, self.session.q(), self.session.at_rest, self.session.executor)
    
    def on_rest(self):
        """HOME -> start (rest) pose"""
        if not self.session.at_home():
            self.log.say("Go Home first: the arm returns to the rest pose from HOME", "bad")
            return
        self._submit("plan", "HOME->start", jobs.plan_rest, self.session.q(), self.session.executor)
    
    def on_add_waypoint(self):
        """Append the current TCP to the waypoint list"""
        p, _=tcp_pose(self.session.q())
        self.window.shapes.append_waypoint(format_point_mm(p))
        self.log.say(f"waypoint added: {np.round(rel(p), 1)} mm")
        
    def on_plan_goto(self):
        """Plan go-to of the go-to tab"""
        form=self.window.goto.form()
        try:
            p, pitch=form.target()
        except FormError as e:
            self.log.say(f"[input] {e}", "bad")
            return
        label=f"go to {np.round(rel(p), 1)} mm"+("" if pitch is None else f", pitch {np.degrees(pitch):.0f} deg")
        self._submit("plan", label, jobs.plan_goto, p, pitch, self.session.q(), form.cartesian, self.session.executor, label)
    
    def on_use_current(self):
        """Copy current TCP and pitch into the go-to form"""
        self.window.goto.set_form(GotoForm.from_pose(*tcp_pose(self.session.q())))
    
    def on_jog(self, jog):
        """Jog: plan a short go-to from the current pose and run it if every check passes"""
        p0, pitch0=tcp_pose(self.session.q())
        p, pitch=jog.target(p0, pitch0)
        if self.window.goto.form().pitch_free:
            pitch=None
        self._submit("plan", jog.describe(), jobs.plan_goto, p, pitch, self.session.q(), True, self.session.executor, jog.describe(), True)
     
    def on_plan(self):
        """Plan motion of the shapes tab"""
        try:
            spec=self.window.shapes.form().to_spec()
        except (FormError, ValueError) as e:
            self.log.say(f"[input] {e}", "bad")
            return
        back=self.window.run.options()["return_home"]
        self._submit("plan", spec.describe(), jobs.plan_shape, spec, self.session.q(), back, self.session.executor)
    
    def _on_planned(self, r):
        """Show PlanResult and keep it as pending plan"""
        if r.error:
            self.log.say(f"PLAN REJECTED: {r.error}", "bad")
            return
        mp=r.motion
        self.log.say(f"planned in {r.seconds:.1f} s: {r.plan.duration:.1f} s total, path {mp.path.duration:.1f} s, {mp.path.traj.length*1000:.0f} mm" if mp is not None else "")
        for n in r.notes:
            self.log.say(f" note: {n}")
        for name, ok, lines in r.checks:
            self.log.say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {'; '.join(lines)}", "ok" if ok else "bad")
        self.log.say("All checks passed: press Run." if r.ok else "PLAN REJECTED: nothing will move.", "ok" if r.ok else "bad")
        self.session.pending=r
        self.window.plots.show_plan(r.plan, r.motion)
        if r.ok and r.auto_run:
            self._refresh_state()
            self.on_run()
            
    def _on_run_done(self, run):
        """Report an executed motion and save the results of a shape"""
        self.session.after_run(run)
        n=len(run.measured) if run.measured is not None else 0
        self.log.say(f"{'Stopped' if run.stopped else 'Done'}: {run.label} ({n}/{len(run.plan.q)} samples)", "bad" if run.stopped else "ok")
        if run.contacts:
            self.log.say(f"  contacts seen: {sorted(run.contacts)}", "bad")
        pose=run.final_pose()
        if pose is not None:
            p, pitch, dist=pose
            self.log.say(f"  TCP {np.round(rel(p), 1)} mm, pitch {np.degrees(pitch):.1f} deg, distance from the target {dist*1000:.3f} mm" if dist is not None else "")
        try:
            row, paths=jobs.save_results(run)
        except Exception as e:
            self.log.say(f" could not save the results: {e}", "bad")
            return
        if row is not None:
            self.log.say(f"  tracking RMS {row['track_rms_mm']:.2f} mm (max {row['track_max_mm']:.2f}), path RMS {row['path_rms_mm']:.2f} mm (max {row['path_max_mm']:.2f}), reached {row['reached']}")
            self.log.say("  saved "+", ".join(str(p.name) for p in paths))
    
    def _tick(self):
        """Periodic: finished jobs and live samples"""
        for name, result, error in self.worker.poll_results():
            self.root.config(cursor="")
            if error is not None:
                self.log.say(f"[error] {name}: {error}", "bad")
            elif name=="plan":
                self._on_planned(result)
            elif name=="run":
                self._on_run_done(result)
            self._refresh_state()
        samples=self.worker.poll_samples()
        if samples:
            self.window.plots.add_samples(samples)
            self.window.status.show(self.session.snapshot())
        self.root.after(REFRESH_MS, self._tick)
        
    def on_close(self):
        """Stop, close the viewer and the arm, quit"""
        if self.worker.busy and not messagebox.askokcancel("Quit", "A motion is running: stop it and quit?"):
            return
        self.worker.request_stop()
        if self.session.real is not None:
            messagebox.showinfo("Real arm", "HOLD THE ARM, then press OK to release the torque.")
        try:
            self.session.close()
        except Exception as e:
            print(f"[close] {e}")
        self.root.destroy()