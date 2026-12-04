"""
status.py 
target, joint angles, TCP and tool pitch (representation of Session.snapshot())
"""
import tkinter as tk
from tkinter import ttk

class StatusPanel(ttk.LabelFrame):
    """Fixed-width block with state of arm"""
    def __init__(self, master, title="State", **kw):
        super().__init__(master, text=title, padding=4, **kw)
        self.var=tk.StringVar()
        ttk.Label(self, textvariable=self.var, font=("TkFixedFont", 9), justify="left").pack(anchor="w")
        
    def show(self, snap):
        p=snap["tcp_mm"]
        lines=[f"target  {snap['target']}"+("  (at rest)" if snap.get("at_rest") else "")]
        lines+=[f"{n[:13]:13s} {v:7.1f} deg" for n, v in snap["joints"].items()]
        lines.append(f"TCP  x {p[0]:6.1f}  y {p[1]:6.1f}  z {p[2]:6.1f} mm")
        lines.append(f"pitch {snap['pitch_deg']:6.1f} deg")
        self.var.set("\n".join(lines))