"""
forms.py 
What the user typed in the GUI and its conversion to the objects of the robot code: Shapeform -> MotionSpec, GotoForm -> target position and pitch. Errors FormError
"""
from dataclasses import dataclass, field
import numpy as np
from src.utils.constants import SHAPE_SIZE, TRAJ_V_MAX, TRAJ_DWELL, SHAPE_CENTRE_VERTICAL, SHAPE_Z_VERTICAL, SHAPE_CENTRE, SHAPE_Z, SHAPE_PITCH_DEG
from .coords import rel

V_MAX_RANGE_MM_S=(1.0, 150.0)
TEXT_SIZE_MM=40.0

class FormError(ValueError):
    """Invalid value typed in a form"""
    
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
    
@dataclass
class GotoForm:
    """Content of the goto tab"""
    x: str="201"
    y: str="0"
    z: str="150"
    pitch: str="45"
    pitch_free: bool=False
    cartesian: bool=True
    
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
    
@dataclass
class Defaults:
    """Initial values of the forms"""
    shape: ShapeForm=field(default_factory=lambda: ShapeForm(waypoints="181, 60, 100\n241, 0, 140\n181, -60, 100\n161, 0, 120", **plane_defaults_mm(plane="horizontal")))
    goto: GotoForm=field(default_factory=GotoForm)
    
