"""
goto_view.py 
Cartesian go-to with all entries and jog buttons
"""
import tkinter as tk
from tkinter import ttk
from ..components.form import FormGrid
from ..model.forms import GotoForm, Jog

JOGS=[
    ("+x fwd", (1, 0, 0), 0),
    ("-x back", (-1, 0, 0), 0),
    ("+y left", (0, 1, 0), 0),
    ("-y right", (0, -1, 0), 0),
    ("+z up", (0, 0, 1), 0),
    ("-z down", (0, 0, -1), 0),
    ("pitch +", (0, 0, 0), 1), 
    ("pitch -", (0, 0, 0), -1)
]
STEPS=["2", "5", "10", "20", "40"]

class GotoView(ttk.Frame):
    """Go-to form and jog pad"""
    def __init__(self, master, defaults, on_plan_goto, on_use_current, on_jog):
        super().__init__(master, padding=6)
        self.grid_=FormGrid(self)
        self.grid_.pack(fill="x")
        for key, label, unit in (("x", "x", "mm"), ("y", "y", "mm"), ("z", "z", "mm"), ("pitch", "tool pitch", "deg  + = down")):
            self.grid_.add_entry(key, label, getattr(defaults, key), unit)
        self.grid_.add_check("pitch_free", "pitch free", defaults.pitch_free)
        self.grid_.add_check("cartesian", "straight Cartesian line (else joint move)", defaults.cartesian)
        bf=ttk.Frame(self)
        bf.pack(anchor="w", pady=4)
        ttk.Button(bf, text="Plan go to", command=on_plan_goto).pack(side="left")
        ttk.Button(bf, text="Use current TCP", command=on_use_current).pack(side="left")
        jf=ttk.LabelFrame(self, text="Jog (plans and runs at once)", padding=4)
        jf.pack(fill="x", pady=6)
        self.step=tk.StringVar(value="10")
        ttk.Label(jf, text="step").grid(row=0, column=0)
        ttk.Combobox(jf, textvariable=self.step, values=STEPS, width=4).grid(row=0, column=1)
        ttk.Label(jf, text="mm / deg x 0.5").grid(row=0, column=2, columnspan=2, sticky="w")
        for i, (label, d, pd) in enumerate(JOGS):
            ttk.Button(jf, text=label, width=8, command=lambda d=d, pd=pd: self._jog(on_jog, d, pd)).grid(
                row=1+i//2, column=i%2*2, columnspan=2, padx=1, pady=1)
            
    def _job(self, on_jog, direction, pitch_dir):
        """Build the Jog of a button"""
        try:
            step=float(self.step.get())
        except ValueError:
            return
        on_jog(Jog(direction, pitch_dir, step))
        
    def form(self):
        """GotoForm with what is typed now"""
        return GotoForm(**self.grid_.values())
    
    def set_form(self, form):
        """Write GotoForm"""
        self.grid_.set_values({
            "x": form.x,
            "y": form.y,
            "z": form.z,
            "pitch": form.pitch
        })