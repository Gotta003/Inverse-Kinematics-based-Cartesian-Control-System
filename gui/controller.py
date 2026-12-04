"""
controller.py
Controller of the control GUI, which receives the events of the views, turns forms into jbs (gui/model/jobs.py) run by the background worker and shows the results. No robot logic inside it
"""
from tkinter import messagebox
import numpy as np
from src.trajectory import SHAPES
from .model.session import Session
from .model.worker import Worker
from .views.main_window import MainWindow
from .model.forms import Defaults

KINDS=list(SHAPES)+["text", "waypoints"]
REFRESH_MS=100

class Controller:
    """Connects views, state and background jobs"""
    def __init__(self, root, viewer=False, session=None):
        self.root=root
        self.session=session or Session(viewer=viewer)
        self.worker=Worker()
        self.window=MainWindow(root, self, KINDS, Defaults(), viewer=self.session.sim.viewer is not None)
        self.log=self.window.log
    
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
        pass
    
    def on_viewer(self):
        pass
    
    def on_plan(self):
        pass
    
    def on_run(self):
        pass
    
    def on_stop(self):
        pass
    
    def on_home(self):
        pass
    
    def on_rest(self):
        pass