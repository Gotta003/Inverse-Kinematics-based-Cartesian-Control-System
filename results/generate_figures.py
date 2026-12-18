import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.size":7,
    "axes.titlesize":7.5,
    "axes.labelsize":7,
    "xtick.labelsize":6,
    "ytick.labelsize":6,
    "lines.linewidth":0.9
})
OUT=f"{REPO_ROOT}/results/"
PAN=38.84

def load(n):
    d=pd.read_csv(f"results/data/trajectory_{n}.csv")
    return d

def plane_xy(d, vertical, cols):
    x, y, z=(d[c].values*1000 for c in cols)
    return (y, z) if vertical else (y, x-PAN)

def draw(ax, n, title):
    d=load(n)
    v="vertical" in n
    on=(d.segment>=0).values
    zc=d.des_x.values if v else d.des_z.values
    plane_val=np.nanmedian(zc[on])
    pen=on&(np.abs(zc-plane_val)<1e-4)
    dx, dy=plane_xy(d, v, ["des_x", "des_y", "des_z"])
    mx, my=plane_xy(d, v, ["tcp_x", "tcp_y", "tcp_z"])
    ax.plot(np.where(pen,dx,np.nan),np.where(pen,dy,np.nan),color="0.65",lw=2.6,solid_capstyle="round",label="planned")
    ax.plot(np.where(pen,mx,np.nan),np.where(pen,my,np.nan),color="C0",lw=0.8,label="measured (real arm)")
    ax.set_aspect("equal"); ax.invert_xaxis()
    rms=np.sqrt(np.nanmean(d.track_err_mm.values[on]**2))
    pr=np.sqrt(np.nanmean(d.path_err_mm.values[on]**2))
    ax.set_title(f"{title}\ntrack {rms:.1f} / path {pr:.1f} mm RMS",pad=2)
    ax.set_xlabel("y [mm]",labelpad=1); ax.set_ylabel("z [mm]" if v else "x [mm]",labelpad=1)
    ax.tick_params(pad=1)

runs=[
    ("square_vertical_hw","square, wall, 150 mm"),
    ("rectangle_vertical_hw","rectangle, wall, 150 mm"),
    ("triangle_vertical_hw","triangle, wall, 250 mm"),
    ("circle_vertical_hw","circle, wall, 250 mm"),
    ("ellipse_vertical_hw","ellipse, wall, 300 mm"),
    ("star_vertical_hw","star, wall, 250 mm"),
    ("heart_vertical_hw","heart, wall, 250 mm"),
    ("figure8_hw","figure-8, table, 160 mm")
]

fig,axs=plt.subplots(2,4,figsize=(7.1,3.9))
for ax,(n,t) in zip(axs.flat,runs): draw(ax,n,t)
h,l=axs[0,0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=2,frameon=False,fontsize=6.5)
fig.tight_layout(pad=0.3,w_pad=0.6,h_pad=1.1,rect=(0,0,1,0.95))
fig.savefig(OUT+"hw_shapes.pdf")
plt.close(fig)

# text
fig,axs=plt.subplots(1,2,figsize=(7.1,1.75),gridspec_kw=dict(width_ratios=[1,1.25]))
draw(axs[0],"text_FLAVIO_hw","text 'FLAVIO', table, 40 mm letters")
draw(axs[1],"text_DIDIER_vertical_hw","text 'DIDIER', wall, 110 mm letters")
fig.tight_layout(pad=0.3,w_pad=1.0); fig.savefig(OUT+"hw_text.pdf")
plt.close(fig)

# compensation: before/after
fig,axs=plt.subplots(1,3,figsize=(7.1,2.05),gridspec_kw=dict(width_ratios=[1,1,1.6]))
draw(axs[0],"figure8_vertical_hw","figure-8, wall, 80 mm,\nno compensation")
draw(axs[1],"figure8_hw","figure-8, table, 160 mm,\nwith compensation")
for n,lab,c in [("figure8_vertical_hw","without compensation","C3"),("figure8_hw","with compensation","C0")]:
    d=load(n); on=(d.segment>=0).values
    t=d.t.values[on]
    t=(t-t[0])/(t[-1]-t[0])
    axs[2].plot(t,d.track_err_mm.values[on],color=c,lw=0.7,label=lab)
axs[2].set_xlabel("normalised path time",labelpad=1)
axs[2].set_ylabel("|TCP - desired| [mm]",labelpad=1)
axs[2].legend(frameon=False,fontsize=6)
axs[2].set_ylim(0,14)
axs[2].set_title("tracking error on the real arm",pad=2)
fig.tight_layout(pad=0.3,w_pad=0.8); fig.savefig(OUT+"hw_compensation.pdf")
plt.close(fig)
