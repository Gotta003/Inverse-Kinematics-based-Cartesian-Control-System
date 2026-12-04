"""
forms.py 
What the user typed in the GUI and its conversion to the objects of the robot code: Shapeform -> MotionSpec, GotoForm -> target position and pitch. Errors FormError
"""
from dataclasses import dataclass, field
import numpy as np
from src.utils.constants import SHAPE_SIZE, TRAJ_V_MAX, TRAJ_DWELL, SHAPE_CENTRE_VERTICAL, SHAPE_Z_VERTICAL, SHAPE_CENTRE, SHAPE_Z, SHAPE_PITCH_DEG
from .coords import rel, base
from src.trajectory import MotionSpec

V_MAX_RANGE_MM_S=(1.0, 150.0)
TEXT_SIZE_MM=40.0

class FormError(ValueError):
    """Invalid value typed in a form"""
    
def parse_waypoints_mm(text):
    """'x,y,z' per line in mm relative to the pan foot -> list of points in the base frame [m]"""
    pts=[]
    for line in str(text).replace(";", "\n").splitlines():
        if not line.strip():
            continue
        vals=[number(v, "waypoint") for v in line.replace(",", " ").split()]
        if len(vals)!=3:
            raise FormError(f"waypoint '{line.strip()}0ì': x, y, z needed")
        pts.append(base(vals))
    if len(pts)<2:
        raise FormError("at least 2 waypoints")
    return pts
    
@dataclass
class ShapeForm:
    """Content of the shapes / text / waypoints tab"""
    kind: str="square"
    plane: str="horizontal"
    cx: str=""
    cy: str=""
    cz: str=""
    size: str=f"{SHAPE_SIZE*1000:.0f}"
    pitch: str=""
    pitch_free: bool=False
    aspect: str="0.6"
    sides: str="6"
    turns: str="2"
    rise: str="60"
    text: str="IRM"
    pen: str="0"
    vmax: str=f"{TRAJ_V_MAX*1000:.0f}"
    dwell: str=f"{TRAJ_DWELL:.1f}"
    waypoints: str=""
    
    def fields_used(self):
        """Which entries matter for the selected motion"""
        k=self.kind
        return {
            "aspect": k in ("rectangle", "ellipse"),
            "sides": k in ("polygon", "start"),
            "turns": k in ("spiral", "helix"),
            "rise": k=="helix",
            "text": k=="text",
            "cx": k!="waypoints",
            "cy": k!="waypoints",
            "cz": k!="waypoints",
            "size": k!="waypoints",
            "waypoints": k=="waypoints"
        }
        
    def to_spec(self):
        """MotionSpec of the form"""
        v_max=number(self.vmax, "max TCP speed")
        if not V_MAX_RANGE_MM_S[0]<=v_max<=V_MAX_RANGE_MM_S[1]:
            raise FormError(f"max TCP speed between {V_MAX_RANGE_MM_S[0]:.0f} and {V_MAX_RANGE_MM_S[1]:.0f} mm/s")
        kw={
            "kind": self.kind,
            "plane": self.plane,
            "size": number(self.size, "size")/1000.0,
            "pitch_deg": None if self.pitch_free else number(self.pitch, "tool pitch"),
            "mode": "position" if self.pitch_free else "pitch", "aspect": number(self.aspect, "aspect"),
            "sides": int(number(self.sides, "sides")), "turns": number(self.turns, "turns"),
            "rise": number(self.rise, "rise")/1000.0, "text": self.text, "pen_lift": number(self.pen, "pen lift")/1000.0,
            "v_max": v_max/1000.0, "dwell": number(self.dwell, "stop at corners")
        }
        if kw["size"]<=0 and self.kind!="waypoints":
            raise FormError("size must be positive")
        if self.kind=="waypoints":
            kw["waypoints"]=parse_waypoints_mm(self.waypoints)
        else:
            c=base([number(self.cx, "centre x"), number(self.cy, "centre y"), number(self.cz, "centre z")])
            kw["centre"], kw["z"]=(float(c[0]), float(c[1])), float(c[2])
        return MotionSpec(**kw)

def number(text, name):
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        raise FormError(f"{name}: '{text}' is not a number") from None

@dataclass
class GotoForm:
    """Content of the goto tab"""
    x: str="201"
    y: str="0"
    z: str="150"
    pitch: str="45"
    pitch_free: bool=False
    cartesian: bool=True
    
    def target(self):
        """(position [m, base frame], pitch [rad] or None) of form or FormError"""
        p=base([number(self.x, "x"), number(self.y, "y"), number(self.z, "z")])
        return p, None if self.pitch_free else float(np.radians(number(self.pitch, "tool pitch")))
    
    @staticmethod
    def from_pose(p_base, pitch):
        """Form filled with pose"""
        p=rel(p_base)
        return GotoForm(f"{p[0]:.1f}", f"{p[1]:.1f}", f"{p[2]:1f}", f"{np.degrees(pitch):.1f}")
    
def plane_defaults_mm(plane):
    """Default centre x, y, z and pitch of the shapes on a plane"""
    centre, z=(SHAPE_CENTRE_VERTICAL, SHAPE_Z_VERTICAL) if plane=="vertical" else (SHAPE_CENTRE, SHAPE_Z)
    c=rel([centre[0], centre[1], z])
    return {
        "cx": f"{c[0]:.1f}",
        "cy": f"{c[1]:.1f}",
        "cz": f"{c[2]:.1f}",
        "pitch": f"{SHAPE_PITCH_DEG[plane]:.0f}"
    }
    
def format_point_mm(p_base):
    """Base-frame point -> 'x,y,z' in mm"""
    p=rel(p_base)
    return f"{p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}"
    
@dataclass
class Defaults:
    """Initial values of the forms"""
    shape: ShapeForm=field(default_factory=lambda: ShapeForm(waypoints="181, 60, 100\n241, 0, 140\n181, -60, 100\n161, 0, 120", **plane_defaults_mm(plane="horizontal")))
    goto: GotoForm=field(default_factory=GotoForm)
    
@dataclass
class Jog:
    """One log step: direction along x/y/z, pitch dir, step"""
    direction: tuple=(0, 0, 0)
    pitch_dir: int=0
    step_mm: float=10.0
    
    def target(self, p_base, pitch):
        """Target position and pitch after the jog from the current pose"""
        p=np.asarray(p_base, dtype=float)+np.asarray(self.direction, dtype=float)*self.step_mm/1000.0
        return p, pitch+np.radians(self.pitch_dir*self.step_mm*0.5)
    
    def describe(self):
        """Readable description for the log"""
        if self.pitch_dir:
            return f"jog pitch {self.pitch_dir*self.step_mm*0.5:+.0f} deg"
        axis="xyz"[int(np.argmax(np.abs(self.direction)))]
        return f"jog {axis} {np.sign(sum(self.direction))*self.step_mm:+.0f} mm"