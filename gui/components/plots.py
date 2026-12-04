"""
plots.py 
Matplotlib widgets generic
    PlotCanvas  Figure+TK canvas
    ArmPlot3D   3D view
    PlanePlot   2D view of plane
    SeriesPlot  one time series
"""
import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class PlotCanvas:
    """Figure inside Tk widget"""
    def __init__(self, master, size=(8.6, 6.2), grid=(2,2), **gridspec):
        self.fig=Figure(figsize=size, dpi=96)
        self.gs=self.fig.add_gridspec(*grid, **gridspec)
        self.canvas=FigureCanvasTkAgg(self.fig, master=master)
        self.widget=self.canvas.get_tk_widget()
        
    def add(self, where, **kw):
        return self.fig.add_subplot(self.gs[where], **kw)
    
    def layout(self):
        self.fig.tight_layout()
        
    def refresh(self):
        self.canvas.draw_idle()
        
class ArmPlot3D:
    """3D view with a table plan, arm a patha nd live trace"""
    def __init__(self, ax, xlim=(-0.05, 0.40), ylim=(-0.22, 0.22), zlim=(0.0, 0.42), view=(22, -135)):
        self.ax=ax
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect((xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.view_init(elev=view[0], azim=view[1])
        xx, yy=np.meshgrid(xlim, ylim)
        ax.plot_surface(xx, yy, np.zeros_like(xx), color="0.85", alpha=0.35)
        self.arm,=ax.plot([], [], [], "-o", color="C1", lw=3, ms=4)
        self.path,=ax.plot([], [], [], color="0.55", lw=2)
        self.travel,=ax.plot([], [], [], color="0.55", lw=1, ls="--")
        self.trace,=ax.plot([], [], [], color="C0", lw=1.2)
    
    @staticmethod
    def _set(line, P):
        P=np.asarray(P, dtype=float).reshape(-1, 3)
        line.set_data_3d(P[:,0], P[:,1], P[:,2])
        
    def set_arm(self, points):
        self._set(self.arm, points)
    
class PlanePlot:
    """2D view: path, travel, live trace and current point"""
    def __init__(self, ax, title="drawing plane"):
        self.ax=ax
        ax.set_title(title, fontsize=9)
        self.path,=ax.plot([], [], color="0.6", lw=3)
        self.travel,=ax.plot([], [], color="0.6", lw=1, ls="--")
        self.trace,=ax.plot([], [], color="C0", lw=1.2)
        self.point,=ax.plot([], [], "o", color="C3", ms=5)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7)
        
class SeriesPlot:
    """One time series"""
    def __init__(self, ax, title="", xlabel="t [s]", floor=0.5):
        self.ax=ax
        self.floor=floor
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        self.line,=ax.plot([], [], color="C0")