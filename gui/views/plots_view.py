"""
plots_view.py 
The plots of the window, built from plots.py 
It converts plans and joints into what the plots draw
"""
import numpy as np

from ..model.coords import joints_points
from ..components.plots import PlotCanvas, ArmPlot3D, PlanePlot, SeriesPlot

TRACE_LEN=600

class PlotsView:
    """3D view, drawing plane and error plot in one canvas"""
    def __init__(self, master):
        self.canvas=PlotCanvas(master, size=(8.6, 6.2), grid=(2, 2), width_ratios=[1.25, 1], height_ratios=[1.6, 1])
        self.widget=self.canvas.widget
        self.arm=ArmPlot3D(self.canvas.add((slice(None), 0), projection="3d"))
        self.plane=PlanePlot(self.canvas.add((0, 1)))
        self.error=SeriesPlot(self.canvas.add((1, 1)), "tracking error |TCP - desired| [mm]")
        self.canvas.layout()
        self.ij=(1, 0)
        self._plan=None
        self._live=([], [], [], [])             # k, q, t, error
    
    def show_arm(self, q):
        """Draw arm at config q"""
        self.arm.set_arm(joints_points(q))
        self.canvas.refresh()