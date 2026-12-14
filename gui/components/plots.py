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

def join_polylines(chunks, dim=3):
    """Several polylines -> one array with NaN rows between them"""
    chunks=[np.asarray(c, dtype=float).reshape(-1, dim) for c in chunks if len(c)]
    if not chunks:
        return np.empty((0, dim))
    return np.vstack([np.vstack([c, np.full((1, dim), np.nan)]) for c in chunks])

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
        
    def set_path(self, drawn, travel=()):
        """Path: lists of polylines"""
        self._set(self.path, join_polylines(drawn))
        self._set(self.travel, join_polylines(travel))
        
    def set_trace(self, points):
        self._set(self.trace, points)
    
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
        
    def set_path(self, drawn, travel=(), xlabel="", ylabel="", mirror_x=True, pad_min=10.0):
        """Path from lists of (N, 2) polylines; limits fitted around it"""
        D=join_polylines(drawn, 2)
        U=join_polylines(travel, 2)
        self.path.set_data(D[:,0], D[:,1])
        self.travel.set_data(U[:,0], U[:,1])
        self.ax.set_xlabel(xlabel, fontsize=8)
        self.ax.set_ylabel(ylabel, fontsize=8)
        pts=np.vstack([x for x in (D, U) if len(x)]) if len(D) or len(U) else np.zeros((1,2))
        pts=pts[~np.isnan(pts).any(axis=1)]
        lo=pts.min(axis=0)
        hi=pts.max(axis=0)
        pad=max(pad_min, 0.15*float((hi-lo).max()))
        self.ax.set_xlim((hi[0]+pad, lo[0]-pad) if mirror_x else (lo[0]-pad, hi[0]+pad))
        self.ax.set_ylim(lo[1]-pad, hi[1]+pad)
        
    def set_trace(self, xy, current=None):
        """Live trace (N, 2) (NaN)"""
        xy=np.asarray(xy, dtype=float).reshape(-1, 2)
        self.trace.set_data(xy[:,0], xy[:,1])
        if current is not None:
            self.point.set_data([current[0]], [current[1]])
        else:
            self.point.set_data([], [])
        
class SeriesPlot:
    """One time series"""
    def __init__(self, ax, title="", xlabel="t [s]", floor=0.5):
        self.ax=ax
        self.floor=floor
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        self.line,=ax.plot([], [], color="C0")
        
    def reset(self, x_max, title=None):
        """Empty series"""
        self.line.set_data([], [])
        self.ax.set_xlim(0, max(x_max, 1.0))
        self.ax.set_ylim(0, self.floor*2)
        if title:
            self.ax.set_title(title, fontsize=9)
            
    def set_data(self, x, y):
        """Data of the series"""
        y=np.asarray(y, dtype=float)
        self.line.set_data(x, y)
        if np.isfinite(y).any():
            self.ax.set_ylim(0, max(self.floor, float(np.nanmax(y))*1.3))