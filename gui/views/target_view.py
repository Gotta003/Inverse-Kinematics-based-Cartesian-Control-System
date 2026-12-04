"""
target_view.py 
TargetView where the motions run, serial port and robot name
"""
import tkinter as tk
from tkinter import ttk

class TargetView(ttk.LabelFrame):
    """Target selection and connection"""
    def __init__(self, master, on_target, on_connect, on_viewer, port="/dev/ttyACM0", robot="jarvis", viewer=False):
        super().__init__(master, text="target", padding=4)
        self.target=tk.StringVar(value="sim")
        self.port=tk.StringVar(value=port)
        self.robot=tk.StringVar(value=robot)
        self.viewer=tk.BooleanVar(value=viewer)
        ttk.Radiobutton(self, text="MuJoCo simulation", variable=self.target, value="sim", command=lambda: on_target("sim")).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(self, text="3-D viewer", variable=self.viewer, command=lambda: on_viewer(self.viewer.get())).grid(row=0, column=2, columnspan=2, sticky="w")
        ttk.Radiobutton(self, text="Real arm", variable=self.target, value="real", command=lambda: on_target("real")).grid(row=1, column=0, sticky="w")
        ttk.Entry(self, textvariable=self.port, width=13).grid(row=1, column=1, sticky="w")
        ttk.Entry(self, textvariable=self.robot, width=8).grid(row=1, column=2, sticky="w")
        self.connect=ttk.Button(self, text="Connect", command=lambda: on_connect(self.port.get(), self.robot.get()))
        self.connect.grid(row=1, column=3, padx=2)
        
    def set_target(self, name):
        """Show selected target"""
        self.target.set(name)
        
    def set_viewer(self, shown):
        """Show 3D viewer open"""
        self.viewer.set(bool(shown))
        
    def set_connected(self, connected):
        """Disable Connect once the real arm is connected"""
        self.connect.state(["disabled"] if connected else ["!disabled"])