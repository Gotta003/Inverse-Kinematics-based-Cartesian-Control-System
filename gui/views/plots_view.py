"""
plots_view.py 
The plots of the window, built from plots.py 
It converts plans and joints into what the plots draw
"""
import numpy as np

from ..model.coords import joints_points, rel, tcp_pose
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
        
    def show_plan(self, plan, motion=None):
        """Draw planned motion and reset the live data"""
        drawn, travel=plan_polylines(plan, motion)
        self.arm.set_path(drawn, travel)
        self.ij, (xl, yl)=view_axes(motion)
        i, j=self.ij
        self.plane.set_path(
            [rel(d)[:,[i,j]] for d in drawn],
            [rel(u)[:,[i,j]] for u in travel],
            xl,
            yl
        )
        self.error.reset(plan.duration)
        self._plan=plan
        self._live=([], [], [], [])
        self.canvas.refresh()
        
def plan_polylines(plan, motion):
    """(drawn, travel) polylines of a plan"""
    if motion is not None and motion.path is not None:
        segs=motion.path.traj.segments
        drawn=[np.array([s.piece.at(l)[0] for l in np.linspace(0, s.piece.length, 40)]) for s in segs if s.pen]
        travel=[np.array([s.piece.at(l)[0] for l in np.linspace(0, s.piece.length, 10)]) for s in segs if not s.pen]
        return drawn, travel
    on=plan.seg>=0
    if on.any():
        return [plan.p_des[on]], []
    return [np.array([tcp_pose(q)[0] for q in plan.q[::2]])], []

def view_axes(motion):
    """Components and labels of 2D view"""
    if motion is not None and motion.spec.plane=="vertical" and motion.spec.kind!="waypoints":
        return (1, 2), ("y [mm] (left +)", "z [mm] (up +)")
    return (1, 0), ("y [mm] (left +)", "x [mm] (forward +)")