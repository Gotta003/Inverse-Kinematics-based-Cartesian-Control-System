"""
shape_view.py 
ShapeView handles the spapes / text / waypoints tab
"""
import tkinter as tk
from tkinter import ttk

from ..model.forms import ShapeForm, TEXT_SIZE_MM
from ..components.form import FormGrid

ENTRIES=[
    ("cx", "centre x", "mm"),
    ("cy", "centre y", "mm"),
    ("cz", "centre z", "mm"),
    ("size", "size", "mm  side / diameter / letter height"),
    ("pitch", "tool pitch", "deg  + = down"),
    ("aspect", "aspect", "rectangle, ellipse"),
    ("sides", "sides / points", "polygon, star"),
    ("turns", "turns", "spiral, helix"),
    ("rise", "rise", "mm  helix"),
    ("text", "text", "A-Z 0-9 - space"),
    ("pen", "pen lift", "mm  0 = none (text: 15)"),
    ("vmax", "max TCP speed", "mm/s"),
    ("dwell", "stop at corners", "s")
]

class ShapeView(ttk.Frame):
    """Form of a shape, text or waypoint list"""
    def __init__(self, master, kinds, defaults, on_plane, on_add_waypoint):
        super().__init__(master, padding=6)
        self.on_plane=on_plane
        self.kind=tk.StringVar(value=defaults.kind)
        self.plane=tk.StringVar(value=defaults.plane)
        top=ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Motion").pack(side="left")
        cb=ttk.Combobox(top, textvariable=self.kind, values=list(kinds), state="readonly", width=12)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._kind_changed())
        pf=ttk.Frame(self)
        pf.pack(fill="x")
        for p, txt in (("horizontal", "table"), ("vertical", "wall in front")):
            ttk.Radiobutton(pf, text=txt, variable=self.plane, value=p, command=lambda: self.on_plane(self.plane.get())).pack(side="left")
        self.grid_=FormGrid(self)
        self.grid_.pack(fill="x")
        for key, label, unit in ENTRIES:
            self.grid_.add_entry(key, label, getattr(defaults, key), unit, width=12 if key=="text" else 8)
        self.grid_.add_check("pitch_free", "pitch free (position only)", defaults.pitch_free)
        ttk.Label(self, text="waypoints x, y, z [mm]; one per line or ';'").pack(anchor="w")
        self.wp=tk.Text(self, width=34, height=4, font=("TkFixedFont", 9))
        self.wp.pack(fill="x")
        self.wp.insert("1.0", defaults.waypoints)
        b=ttk.Frame(self)
        b.pack(anchor="w")
        ttk.Button(b, text="Add current TCP", command=on_add_waypoint).pack(side="left")
        ttk.Button(b, text="Clear", command=lambda: self.wp.delete("1.0", "end")).pack(side="left")
        self._last_size=defaults.size
        self._kind_changed()
        
    def form(self):
        """ShapeForm with what is typed now"""
        v=self.grid_.values()
        return ShapeForm(kind=self.kind.get(), plane=self.plane.get(), waypoints=self.wp.get("1.0", "end"), **v)
        
    def _kind_changed(self):
        """Enable the entries of the selected motion"""
        f=self.form()
        used=f.fields_used()
        self.grid_.enable({k: on for k, on in used.items() if k!="waypoints"})
        on=used["waypoints"]
        self.wp.configure(state="normal" if on else "disabled", background="white" if on else "#eee")
        size=self.grid_.vars["size"].get()
        if f.kind=="text" and size!=f"{TEXT_SIZE_MM:.0f}":
            self._last_size=size
            self.grid_.vars["size"].set(f"{TEXT_SIZE_MM:.0f}")
        elif f.kind!="text" and size==f"{TEXT_SIZE_MM:.0f}":
            self.grid_.vars["size"].set(self._last_size)
        
    def set_values(self, values):
        """Write some entries"""
        self.grid_.set_values(values)
        
    def set_kind(self, kind):
        """Select a motion"""
        self.kind.set(kind)
        self._kind_changed()
        
    def set_plane(self, plane):
        """Select a plane"""
        self.plane.set(plane)
        self.on_plane(plane)
        
    def append_waypoint(self, line):
        """Add one line to waypoint list and select waypoints motion"""
        self.set_kind("waypoints")
        text=self.wp.get("1.0", "end").rstrip("\n")
        self.wp.insert("end", ("\n" if text.strip() else "")+line)