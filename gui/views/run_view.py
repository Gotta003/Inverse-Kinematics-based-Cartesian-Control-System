"""
run_view.py 
RunView: Plan / Run / Stop / Home /Rest and run options
"""
import tkinter as tk
from tkinter import ttk

from ..components.buttons import ButtonBar

class RunView(ttk.Frame):
    """Run controls"""
    def __init__(self, master, on_plan, on_run, on_stop, on_home, on_rest):
        super().__init__(master)
        self.bar=ButtonBar(self, [("plan", "Plan", on_plan), ("run", "Run", on_run), ("stop", "Stop", on_stop),
                                  ("home", "Home", on_home), ("rest", "Rest", on_rest)])
        self.bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.return_home=tk.BooleanVar(value=True)
        self.realtime=tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="return home after a shape", variable=self.return_home).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(self, text="real time (sim)", variable=self.realtime).grid(row=1, column=1, sticky="w")
        
    def options(self):
        return {
            "return_home": self.return_home.get(),
            "realtime": self.realtime.get()
        }
        
    def set_state(self, busy, can_run):
        self.bar.enable({
            "plan": not busy,
            "home": not busy,
            "rest": not busy,
            "stop": busy,
            "run": can_run and not busy
        })