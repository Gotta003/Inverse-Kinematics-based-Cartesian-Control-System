"""
main_window.py 
MainWindow: layout of control GUI on left target, tabs, status and right plots and log
"""
from tkinter import ttk
from ..components.log import LogPanel
from .target_view import TargetView
from .plots_view import PlotsView
from .run_view import RunView
from .shape_view import ShapeView
from .goto_view import GotoView
from ..components.status import StatusPanel

class MainWindow:
    """Builds every view in root"""
    def __init__(self, root, events, kinds, defaults, viewer=False):
        root.title("SO-101 Cartesian Control - IK-based controller")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        left=ttk.Frame(root, padding=6)
        left.grid(row=0, column=0, sticky="ns")
        right=ttk.Frame(root, padding=4)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        
        self.target=TargetView(left, events.on_target, events.on_connect, events.on_viewer, viewer=viewer)
        self.target.pack(fill="x")
        tabs=ttk.Notebook(left)
        tabs.pack(fill="x", pady=6)
        self.shapes=ShapeView(tabs, kinds, defaults.shape, events.on_plane, events.on_add_waypoint)
        tabs.add(self.shapes, text="Shapes / text / waypoints")
        self.goto=GotoView(tabs, defaults.goto, events.on_plan_goto, events.on_use_current, events.on_jog)
        tabs.add(self.goto, text="Go to / Jog")
        self.run=RunView(left, events.on_plan, events.on_run, events.on_stop, events.on_home, events.on_rest)
        self.run.pack(fill="x")
        self.status=StatusPanel(left)
        self.status.pack(fill="x", pady=6)
        
        self.plots=PlotsView(right)
        self.plots.widget.grid(row=0, column=0, sticky="nsew")
        self.log=LogPanel(right, height=10)
        self.log.grid(row=1, column=0, sticky="nsew", pady=(4, 0))