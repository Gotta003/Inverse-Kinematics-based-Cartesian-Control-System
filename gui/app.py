"""
app.py
Entry point of the GUI

Run:
    python gui/app.py
    python gui/app.py --viewer      Opens MuJoCo 3D viewer
"""
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import argparse
import tkinter as tk
from tkinter import ttk

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--viewer", action="store_true", help="open MuJoCo 3D Viewer")
    args=p.parse_args(argv)
    from gui.controller import Controller
    root=tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    Controller(root, viewer=args.viewer)
    root.mainloop()
    
if __name__=="__main__":
    main()