"""
form.py 
FormGrid with a grid of rows with each bound to a StringVar or a checkbox to a BooleanVar, read and written as a dict, rows enabled and disabled by name
"""
import tkinter as tk
from tkinter import ttk

class FormGrid(ttk.Frame):
    """Rows of label + entry + unit"""
    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.vars={}
        self.widgets={}
        self._row=0

    def add_entry(self, key, label, value="", unit="", width=8):
        """Row with an entry bound to a StringVar"""
        var=tk.StringVar(value=str(value))
        ttk.Label(self, text=label).grid(row=self._row, column=0, sticky="w")
        e=ttk.Entry(self, textvariable=var, width=width)
        e.grid(row=self._row, column=1, sticky="w")
        if unit:
            ttk.Label(self, text=unit, foreground="#666").grid(row=self._row, column=2, sticky="w")
        self.vars[key]=var
        self.widgets[key]=e
        self._row+=1
        return e
    
    def add_check(self, key, label, value=False, command=None):
        """Row with a checkbox bound to a BooleanVar"""
        var=tk.BooleanVar(value=bool(value))
        c=ttk.Checkbutton(self, text=label, variable=var, command=command)
        c.grid(row=self._row, column=0, columnspan=3, sticky="w")
        self.vars[key]=var
        self.widgets[key]=c
        self._row+=1
        return c
    
    def values(self):
        return {k: v.get() for k, v in self.vars.items()}
    
    def enable(self, flags):
        for k, on in flags.items():
            for k in self.widgets:
                self.widgets[k].state(["!disabled"] if on else ["disabled"])
                
    def set_values(self, values):
        """Write the rows present in values"""
        for k, v in values.items():
            if k in self.vars:
                self.vars[k].set(v)
                
    def add_widget(self, widget, columnspan=3, **grid):
        """Any other widget on its own row"""
        widget.grid(row=self._row, column=0, columnspan=columnspan, sticky=grid.pop("sticky", "w"), **grid)
        self._row+=1
        return widget
    