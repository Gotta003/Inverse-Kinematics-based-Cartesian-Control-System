"""
buttons.py 
ButtonBar is a row of named buttons with equal width
"""
from tkinter import ttk

class ButtonBar(ttk.Frame):
    """Buttons in one row"""
    def __init__(self, master, buttons, **kw):
        super().__init__(master, **kw)
        self.buttons={}
        for i, (name, text, command) in enumerate(buttons):
            b=ttk.Button(self, text=text, command=command)
            b.grid(row=0, column=i, padx=2, sticky="ew")
            self.columnconfigure(i, weight=1)
            self.buttons[name]=b
    
    def enable(self, flags):
        for name, on in flags.items():
            self.buttons[name].state(["!disabled"] if on else ["disabled"])