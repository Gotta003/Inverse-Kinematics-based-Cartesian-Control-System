"""
trajectory_demo.py - FINAL DEMONSTRATION

The TCP traces a predefined shape, writes a text or follows Cartesian waypoints P1 -> ... -> PN 

Outputs:
    results/data/trajectory_<name>_<sim|hw>.csv     planned and measured
    results/figures/trajectory_<name>_<sim|hw>.csv  drawing plane, errors, speeds
    results/data/trajectory_runs.csv                one row per executed motion
    
Run:
    python hardware/trajectory_demo.py                                   interactive session in MuJoCo (viewer)
    python hardware/trajectory_demo.py --port /dev/ttyACM0               interactive session on the real arm
    python hardware/trajectory_demo.py --shape square --dry-run          plan + checks only, nothing moves
    python hardware/trajectory_demo.py --port /dev/ttyACM0 --shape circle --size 0.04      small motion first
    python hardware/trajectory_demo.py --shape triangle --plane vertical
    python hardware/trajectory_demo.py --text IRM --size 0.04
    python hardware/trajectory_demo.py --waypoints "0.22,0.06,0.10; 0.28,0.0,0.14; 0.22,-0.06,0.10"
    python hardware/trajectory_demo.py --start compact --home 0 -30 30 60 0       other start (simulation) / home
"""
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import argparse