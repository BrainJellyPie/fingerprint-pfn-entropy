"""Colours, fonts and drawing functions shared by the figures."""

import numpy as np
import matplotlib as mpl
from matplotlib.colors import to_rgb, LinearSegmentedColormap
from matplotlib.patches import Polygon
import matplotlib.patheffects as pe

PROPOSED = "#A63A40"
COL = {
    "Fingerprint-PFN": PROPOSED,
    "NSB (true K)": "#7C5A93",
    "NSB (Chao1 K)": "#B19DC0",
    "PYM": "#BC862F",
    "JVHW": "#5FA18A",
    "Unseen": "#4C8DB0",
    "CWJ": "#25426F",
    "Chao–Shen": "#6B665F",
    "Grassberger": "#A8A196",
    "Miller–Madow": "#C2BBAF",
    "Plug-in": "#B3AA9B",
    "Jackknife": "#B5AEA2",
    "James–Stein": "#A29C92",
    "Zhang": "#8E877D",
}
INK = "#2A2A2E"
GREY = "#6B665F"
LIGHT = "#ECE8E1"


def setup(sizes=(21, 19, 17)):
    mpl.rcParams.update(
        {
            "font.family": "Inter",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Inter",
            "mathtext.it": "Inter:italic",
            "mathtext.bf": "Inter:bold",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#55514D",
            "axes.linewidth": 1.6,
            "xtick.color": "#403E3C",
            "ytick.color": "#403E3C",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "axes.titlepad": 10,
            "legend.handlelength": 1.6,
        }
    )


def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(1 - a * (1 - r))


def glow(ax, x, y, c, lw=3.2, z=5, ms=None, marker="o", ls="-", alpha=1.0, label=None, mfc=None):
    for k, a in ((2.9, 0.07), (1.9, 0.10)):
        ax.plot(x, y, color=c, lw=lw * k, alpha=a * alpha, solid_capstyle="round", zorder=z - 0.5, ls=ls)
    return ax.plot(
        x,
        y,
        color=c,
        lw=lw,
        marker=marker if ms else None,
        ms=ms or 0,
        mfc=mfc or "white",
        mec=c,
        mew=2.2,
        zorder=z,
        ls=ls,
        alpha=alpha,
        label=label,
    )[0]


def grad_under(ax, x, y, c, base=None, a_top=0.35, a_bot=0.0, z=1):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ylo = ax.get_ylim()[0] if base is None else base
    verts = np.r_[np.c_[x, y], [[x[-1], ylo], [x[0], ylo]]]
    poly = Polygon(verts, closed=True, fc="none", ec="none")
    ax.add_patch(poly)
    rgb = to_rgb(c)
    g = np.linspace(0, 1, 256)[:, None]
    cm = LinearSegmentedColormap.from_list("g", [(*rgb, a_bot), (*rgb, a_top)])
    im = ax.imshow(
        g,
        extent=(x.min(), x.max(), ylo, y.max()),
        origin="lower",
        cmap=cm,
        aspect="auto",
        zorder=z,
        interpolation="bicubic",
    )
    im.set_clip_path(poly)


def grad_band(ax, x, lo, hi, c, a=0.22, z=1):
    ax.fill_between(x, lo, hi, color=c, alpha=a, lw=0, zorder=z)


def gbar(ax, x, h, w, c, base=0.0, z=3, horizontal=False, a0=0.55, a1=1.0):
    """Bar with a vertical or horizontal colour gradient."""
    rgb = to_rgb(c)
    cm = LinearSegmentedColormap.from_list("g", [tint(c, a0), rgb])
    if horizontal:
        g = np.linspace(0, 1, 256)[None, :]
        ax.imshow(
            g,
            extent=(base, base + h, x - w / 2, x + w / 2),
            origin="lower",
            cmap=cm,
            aspect="auto",
            zorder=z,
            interpolation="bicubic",
        )
    else:
        g = np.linspace(0, 1, 256)[:, None]
        ax.imshow(
            g,
            extent=(x - w / 2, x + w / 2, base, base + h),
            origin="lower",
            cmap=cm,
            aspect="auto",
            zorder=z,
            interpolation="bicubic",
        )


def clean(ax, grid_y=True, grid_x=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, color=LIGHT, lw=1.2, zorder=0)
    if grid_x:
        ax.xaxis.grid(True, color=LIGHT, lw=1.2, zorder=0)
    ax.set_axisbelow(True)


def letter(fig, ax, s, dx=-0.055, dy=0.02, fs=27):
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=fs, fontweight="bold", color=INK, ha="left", va="bottom")


def outline(t, c="white", w=4):
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=c)])
    return t


DIVERGE = LinearSegmentedColormap.from_list("div", ["#25426F", "#8DB0C8", "#FAF8F4", "#CF8877", "#8A2A35"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#FAF8F4", "#CFD8E3", "#8397B8", "#47598A", "#1E2F50"])
