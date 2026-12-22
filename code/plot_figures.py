"""Draw the figures of the article from fig_data.json (python plot_figures.py fig_data.json).
Needs matplotlib, numpy and pandas, with figstyle.py next to this file; the Inter font is recommended.
Figures are drawn 18 in wide and scaled to the text width of the page."""

import sys, json, pathlib, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, LinearSegmentedColormap, Normalize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle

D = json.load(open(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else HERE / "fig_data.json"))
ns = np.array(D["ns"])

# ---------------------------------------------------------------- sizes, colours and markers
SZ, SA, ST, SL = 24, 22, 21, 30  # base (titles, axis labels), legend and annotations, ticks, panel letters
LW_O, LW_B, LW_R = 4.2, 2.6, 1.6  # Fingerprint-PFN, other estimators, reference lines
MS_O, MS_B = 11.5, 9.5  # marker sizes of lines
SC_O, SC_B = 230, 165  # marker sizes of dot plots
INK, GREY, GRID, AXC, BAND = "#2A2A2E", "#6B665F", "#E6E1D8", "#55514D", "#F6F3EE"
OC, OD, OL = figstyle.PROPOSED, "#6B1E2B", "#E0B4A9"  # colour of Fingerprint-PFN with a dark and a light shade
FW = 18.0  # figure width in inches


def setup():
    figstyle.setup()
    mpl.rcParams.update(
        {
            "font.size": SZ,
            "axes.labelsize": SZ,
            "legend.fontsize": SA,
            "xtick.labelsize": ST,
            "ytick.labelsize": ST,
            "axes.labelpad": 7,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 1.3,
            "legend.labelspacing": 0.3,
            "legend.borderaxespad": 0.15,
            "legend.handlelength": 1.7,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


setup()
PROPOSED, PROPOSED_K, NSB, UNS = "Fingerprint-PFN", "Fingerprint-PFN+K", "NSB (true K)", "Unseen"
COL = {**figstyle.COL, PROPOSED_K: OD}
MARK = {
    PROPOSED: "o",
    PROPOSED_K: "*",
    NSB: "D",
    UNS: "s",
    "CWJ": "^",
    "PYM": "v",
    "JVHW": "P",
    "Chao–Shen": "X",
    "Plug-in": "o",
}
MSIZE = {"*": 1.75, "D": 0.86, "s": 0.92, "^": 1.08, "v": 1.08, "P": 1.12, "X": 1.12, "o": 0.95}
LBL = {
    PROPOSED: "Fingerprint-PFN",
    PROPOSED_K: "Fingerprint-PFN+$K$",
    NSB: "NSB, true $K$",
    UNS: "Unseen",
    "NSB (alphabet K)": "NSB, alphabet $K$",
    "NSB (Chao1 K)": "NSB, Chao1 $K$",
}
SHOW = [NSB, UNS, "PYM", "CWJ", "JVHW", "Chao–Shen", "Plug-in"]
XT = ["100", "300", "1k", "3k", "10k", "30k"]
SHORT = {
    "E. coli genome 11-mers": "E. coli 11-mers",
    "E. coli genome 8-mers": "E. coli 8-mers",
    "Fashion-MNIST 4x4 patches": "Fashion-MNIST patches",
    "Words (Arabic)": "Arabic words",
    "Words (French)": "French words",
    "Words (Russian)": "Russian words",
    "Words (Turkish)": "Turkish words",
    "B. subtilis genome 11-mers": "B. subtilis 11-mers",
    "B. subtilis genome 8-mers": "B. subtilis 8-mers",
    "Yeast chr. IV 10-mers": "Yeast 10-mers",
    "Yeast chr. IV 7-mers": "Yeast 7-mers",
}
CSHORT = {
    "Austen, Sense and Sensibility": "Austen, Sense & Sens.",
    "E. coli genome 8-mer stream": "E. coli genome 8-mers",
    "E. coli proteome 3-mer stream": "E. coli proteome 3-mers",
    "Edgeworth, Parent's Assistant": "Edgeworth, Parent's Asst.",
    "matplotlib identifiers": "matplotlib code",
    "pandas identifiers": "pandas code",
    "scikit-learn identifiers": "scikit-learn code",
}
LNAME = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "tr": "Turkish",
    "vi": "Vietnamese",
}
_IT = any(("Inter" in f.name) and f.style == "italic" for f in mpl.font_manager.fontManager.ttflist)
if _IT:
    mpl.rcParams["mathtext.it"] = "Inter:italic"


def lab(e):
    return LBL.get(e, e)


def sp(s):
    """Species names in italics."""
    if not _IT:
        return s
    for a, b in (("E.", "coli"), ("B.", "subtilis")):
        s = s.replace(f"{a} {b}", rf"$\mathit{{{a}}}\,\mathit{{{b}}}$")
    return s


# ---------------------------------------------------------------- drawing helpers
def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(1 - a * (1 - r))


def mix(c0, c1, t):
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return tuple((1 - t) * a + t * b)


def text_on(c):
    """White or dark text, whichever has the higher contrast on the colour c."""
    f = lambda v: np.where(
        np.array(v) <= 0.03928, np.array(v) / 12.92, ((np.array(v) + 0.055) / 1.055) ** 2.4
    ) @ np.array([0.2126, 0.7152, 0.0722])
    L = f(to_rgb(c))
    return "white" if 1.05 / (L + 0.05) > (L + 0.05) / (f(to_rgb(INK)) + 0.05) else INK


def panel(fig, x, y, w, h):
    """Axes with the lower left corner at (x, y); all lengths in inches."""
    return fig.add_axes([x / FW, y / fig.get_figheight(), w / FW, h / fig.get_figheight()])


def head(fig, x, y, letter, title):
    """Panel letter and title on one baseline, at (x, y) in inches."""
    H_ = fig.get_figheight()
    fig.text(x / FW, y / H_, letter, fontsize=SL, fontweight="bold", color=INK, ha="left", va="baseline")
    if title:
        fig.text((x + 0.44) / FW, y / H_, title, fontsize=SZ, color=INK, ha="left", va="baseline")


def frameless(ax, grid="y"):
    """Bottom axis line only, light gridlines, no tick marks on the vertical axis."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXC)
    ax.spines["bottom"].set_linewidth(1.6)
    ax.tick_params(axis="x", length=6, width=1.5, color=AXC)
    ax.tick_params(axis="y", length=0)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, lw=1.3)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, lw=1.3)
    ax.set_axisbelow(True)


def bands(ax, rows, half=0.5):
    """Light band behind every second row, from the labels to the marks."""
    for i, y in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(y - half, y + half, color=BAND, lw=0, zorder=0)


def series(ax, x, y, e, proposed=False, ls=None, c=None, marker=None, lw=None, z=None, ms=None):
    """One estimator: colour and marker are the same in every figure."""
    c = c or COL[e]
    m = marker or MARK[e]
    ls = ls or ("--" if e == NSB else "-")
    if proposed:
        return figstyle.glow(
            ax,
            x,
            y,
            c,
            lw=lw or LW_O,
            ms=(ms or MS_O) * (MSIZE["*"] if m == "*" else 1),
            marker=m,
            z=z or 9,
            mfc=c if m == "*" else "white",
            ls=ls,
        )
    (ln,) = ax.plot(x, y, color=c, lw=lw or LW_B, ls=ls, zorder=z or 5, solid_capstyle="round")
    ln.set_path_effects([pe.Stroke(linewidth=(lw or LW_B) + 1.6, foreground="white", alpha=0.8), pe.Normal()])
    ax.plot(x, y, ls="", marker=m, ms=(ms or MS_B) * MSIZE[m], color=c, mec="white", mew=1.1, zorder=(z or 5) + 0.2)
    return ln


def key(e, label=None, proposed=False, c=None, ls=None, marker=None):
    """Legend entry of an estimator."""
    c = c or COL[e]
    m = marker or MARK[e]
    k = MSIZE["*"] if m == "*" else 1
    if proposed:
        return Line2D(
            [],
            [],
            color=c,
            lw=LW_O + 0.4,
            marker=m,
            ms=(MS_O + 0.5) * k,
            mfc=c if m == "*" else "white",
            mec=c,
            mew=2.4 if m != "*" else 1,
            label=label or lab(e),
            ls=ls or "-",
        )
    return Line2D(
        [],
        [],
        color=c,
        lw=LW_B + 0.4,
        ls=ls or ("--" if e == NSB else "-"),
        marker=m,
        ms=(MS_B + 0.5) * MSIZE[m],
        mec="white",
        mew=1.0,
        label=label or lab(e),
    )


def dot(c, label, marker="o", ms=15, **kw):
    return Line2D([], [], marker=marker, ls="", ms=ms, color=c, label=label, **{"mec": "white", "mew": 1.2, **kw})


def top_legend(fig, handles, y, x0=0.10, x1=17.9, **kw):
    """One row of entries spread over the width of the figure, centred at height y (inches)."""
    H_ = fig.get_figheight()
    return fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(x0 / FW, y / H_, (x1 - x0) / FW, 0),
        mode="expand",
        ncol=len(handles),
        borderaxespad=0,
        **{"handlelength": 1.75, **kw},
    )


def gradseg(ax, x0, x1, y, c0, c1, lw=9, z=2, logx=True, n=48, cap="round"):
    """Horizontal connector whose colour runs from c0 (at x0) to c1 (at x1)."""
    xs = np.geomspace(x0, x1, n) if (logx and x0 > 0 and x1 > 0) else np.linspace(x0, x1, n)
    pts = np.c_[xs, np.full(n, y)]
    segs = np.stack([pts[:-1], pts[1:]], 1)
    ax.add_collection(
        LineCollection(
            segs, colors=[mix(c0, c1, t) for t in np.linspace(0, 1, n - 1)], linewidths=lw, capstyle=cap, zorder=z
        )
    )


def tiles(ax, M, cmap, vmin, vmax, fmt=None, gap=0.07, rad=0.16, fs=SA, bold=lambda i, j: False, origin="upper"):
    norm = Normalize(vmin, vmax)
    R_, C_ = M.shape
    for i in range(R_):
        for j in range(C_):
            v = M[i, j]
            xy = (j - 0.5 + gap / 2, i - 0.5 + gap / 2)
            box = f"round,pad=0,rounding_size={rad}"
            if not np.isfinite(v):
                ax.add_patch(
                    FancyBboxPatch(
                        xy, 1 - gap, 1 - gap, boxstyle=box, fc="white", ec="#CFC8BB", lw=0.0, hatch="////", zorder=1
                    )
                )
                continue
            c = cmap(norm(v))
            ax.add_patch(FancyBboxPatch(xy, 1 - gap, 1 - gap, boxstyle=box, fc=c, ec="white", lw=0.6, zorder=2))
            if fmt:
                ax.text(
                    j,
                    i,
                    fmt(v),
                    ha="center",
                    va="center",
                    fontsize=fs,
                    color=text_on(c[:3]),
                    fontweight="bold" if bold(i, j) else "normal",
                    zorder=3,
                )
    ax.set_xlim(-0.5, C_ - 0.5)
    ax.set_ylim((R_ - 0.5, -0.5) if origin == "upper" else (-0.5, R_ - 0.5))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)


def logx_ns(ax, labels=XT, xs=ns):
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.minorticks_off()
    ax.margins(x=0.05)


def ylog(ax, ticks, lim=None):
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    if lim:
        ax.set_ylim(*lim)


def xlog(ax, ticks, lim, labels=None):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels or [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(*lim)


def arr(rows):
    return np.array([[np.nan if v is None else v for v in r] for r in rows])


def highlight(ax, name=("FP-PFN", PROPOSED)):
    for t in ax.get_yticklabels():
        if t.get_text() in name:
            t.set_color(OC)
            t.set_fontweight("bold")


RANK_CM = LinearSegmentedColormap.from_list("rk", ["#571722", "#A63A40", "#D99A90", "#F1DDD5", "#FAF8F4"])


# ---------------------------------------------------------------- figure 2
def fig2():
    fig = plt.figure(figsize=(FW, 10.1))
    ROW1, ROW2 = 9.02, 4.28
    top_legend(fig, [key(PROPOSED, proposed=True)] + [key(e) for e in SHOW], 9.82)
    head(fig, 0.05, ROW1, "a", "RMSE")
    ax = panel(fig, 1.26, 5.72, 4.44, 3.02)
    ci = np.array(D["fig2_ci_proposed"])
    ax.fill_between(ns, ci[:, 0], ci[:, 1], color=OC, alpha=0.15, lw=0, zorder=1)
    for e in SHOW[::-1]:
        series(ax, ns, D["fig2_rmse"][e], e)
    series(ax, ns, D["fig2_rmse"][PROPOSED], PROPOSED, proposed=True)
    logx_ns(ax)
    ylog(ax, [0.03, 0.1, 0.3, 1, 3], (0.017, 6.2))
    frameless(ax)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("RMSE (nats)")
    head(fig, 6.0, ROW1, "b", "Mean bias")
    ax = panel(fig, 7.0, 5.72, 4.3, 3.02)
    ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e in SHOW[:-1][::-1]:
        series(ax, ns, D["fig2_bias"][e], e)
    series(ax, ns, D["fig2_bias"][PROPOSED], PROPOSED, proposed=True)
    logx_ns(ax)
    ax.set_ylim(-2.25, 0.62)
    ax.set_yticks([-2, -1, 0])
    frameless(ax)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Mean bias (nats)")
    head(fig, 0.05, ROW2, "c", "Mean rank")
    ax = panel(fig, 2.0, 1.05, 3.7, 3.0)
    rows = [PROPOSED] + SHOW[:-1]
    M = np.array([[D["fig2_rank"][str(n)][e] for n in ns] for e in rows])
    tiles(ax, M, RANK_CM, 1, 9, fmt=lambda v: f"{v:.1f}", bold=lambda i, j: i == 0, fs=ST)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels(XT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["FP-PFN"] + [lab(r) for r in rows[1:]])
    highlight(ax)
    ax.set_xlabel("Sample size $n$")
    head(fig, 6.0, ROW2, "d", "Sample size factor")
    ax = panel(fig, 7.0, 1.05, 4.3, 3.0)
    Sd = pd.DataFrame(D["fig2_savings"])
    Sd = Sd[Sd["n"] <= 10000]
    xs = sorted(Sd["n"].unique())
    ax.axhline(1, color=AXC, lw=LW_R, zorder=3)
    for i, n in enumerate(xs):
        g = Sd[Sd["n"] == n].sort_values("factor")
        fv = g["factor"].values
        above = (g["censored"] == "above").values
        below = (g["censored"] == "below").values
        med = float(np.median(np.where(below, 0.0, fv)))
        figstyle.gbar(ax, i, med - 1.0, 0.74, OC, base=1.0, z=2, a0=0.08, a1=0.42)
        off = np.zeros(len(g))
        off[np.argsort(np.where(below, 0.0, fv))] = np.tile([-0.24, 0.0, 0.24], len(g))[
            : len(g)
        ]  # neighbours in rank are drawn side by side
        for m, k, mk in ((~above & ~below, fv, "o"), (above, fv, "^"), (below, np.full(len(g), 0.62), "v")):
            ax.scatter(
                i + off[m], k[m], s=SC_B * 0.72, marker=mk, color=tint(OC, 0.78), edgecolor="white", lw=1.2, zorder=4
            )
        ax.plot([i - 0.37, i + 0.37], [med, med], color=OD, lw=LW_O, zorder=5, solid_capstyle="round")
        ax.text(i, 24.5, f"{med:.1f}", ha="center", va="center", fontsize=SA, color=OD, fontweight="bold")
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(XT[:5])
    ylog(ax, [1, 3, 10], (0.45, 36))
    frameless(ax)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Sample size ratio")
    head(fig, 11.55, ROW1, "e", "RMSE ratio by data set")
    ax = panel(fig, 15.2, 1.62, 2.65, 7.12)
    y, ticks, labs = 0.0, [], []
    for grp, name in (("test", "Test"), ("confirmation", "Confirmation")):
        ax.text(
            -3.62 / 2.65,
            y,
            name,
            transform=ax.get_yaxis_transform(),
            fontsize=SA,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
        )
        y += 1
        first = y
        for r in sorted([r for r in D["forest"] if r["set"] == grp], key=lambda r: r["ratio"]):
            c = OC if r["hi"] < 1 else ("#403E3C" if r["lo"] > 1 else "#9A9387")
            gradseg(ax, r["lo"], r["hi"], y, tint(c, 0.45), tint(c, 0.45), z=3)
            ax.scatter(
                [r["ratio_nsb_true_k"]],
                [y],
                s=SC_B,
                marker="D",
                facecolor="white",
                edgecolor=COL[NSB],
                lw=2.4,
                zorder=4,
            )
            ax.scatter([r["ratio"]], [y], s=SC_O, color=c, edgecolor="white", lw=1.8, zorder=5)
            ticks.append(y)
            labs.append(sp(SHORT.get(r["data"], r["data"])))
            y += 1
        for k in np.arange(first, y, 2):
            ax.axhspan(k - 0.5, k + 0.5, xmin=-3.62 / 2.65, color=BAND, lw=0, zorder=0, clip_on=False)
        y += 0.25
    ax.axvline(1, color=AXC, lw=LW_R + 0.4, zorder=2)
    xlog(ax, [0.5, 1, 2, 4], (0.38, 5.6))
    ax.set_ylim(y - 0.75, -0.55)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs)
    frameless(ax, grid="x")
    ax.set_xlabel("RMSE ratio, FP-PFN / other", ha="right", x=1.0)
    fig.legend(
        handles=[
            dot(OC, "vs best competitor", ms=16),
            dot("white", "vs NSB, true $K$", "D", 12.5, mec=COL[NSB], mew=2.4),
        ],
        loc="center right",
        bbox_to_anchor=(17.9 / FW, 0.28 / 10.1),
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.9,
        borderaxespad=0,
    )
    return fig


# ---------------------------------------------------------------- figure 3
def fig3():
    fig = plt.figure(figsize=(FW, 10.1))
    est = [PROPOSED, "PYM", NSB, UNS, "CWJ"]
    s_, r_ = np.array(D["zipf_s"]), np.array(D["zipf_ratio"])
    y0, h, w, gap = 6.62, 2.72, 2.68, 0.42
    head(fig, 0.05, 9.60, "a", "")
    for i, e in enumerate(est):
        x0 = 1.2 + i * (w + gap)
        ax = panel(fig, x0, y0, w, h)
        B = arr(D["zipf_bias"][e])
        sm = tiles(ax, B, figstyle.DIVERGE, -1.5, 1.5, gap=0.08, rad=0.12, origin="lower")
        own = e == PROPOSED
        for x, s, ha, c in (
            (x0, "FP-PFN" if own else lab(e), "left", OC if own else INK),
            (x0 + w, f"{np.nanmean(np.abs(B)):.3f}", "right", OD if own else GREY),
        ):
            fig.text(
                x / FW,
                9.60 / 10.1,
                s,
                fontsize=SA if ha == "left" else ST,
                color=c,
                ha=ha,
                va="baseline",
                fontweight="bold" if own else "normal",
            )
        k = [j for j, v in enumerate(r_) if abs(np.log10(v) - round(np.log10(v))) < 1e-6]
        ax.set_xticks(k)
        ax.set_xticklabels([f"{r_[j]:g}" for j in k])
        yt = list(range(0, len(s_), 2))
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{s_[j]:.1f}" for j in yt] if i == 0 else [])
        if i == 0:
            ax.set_ylabel("Exponent $s$")
        if i == 2:
            ax.set_xlabel(r"Undersampling ratio $n/e^{H}$")
    cax = panel(fig, 1.2 + 5 * w + 4 * gap + 0.28, y0 + 0.05, 0.2, h - 0.1)
    cb = fig.colorbar(sm, cax=cax, ticks=[-1.5, -0.75, 0, 0.75, 1.5])
    cb.ax.set_yticklabels(["−1.5", "", "0", "", "1.5"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=ST, length=0)
    cb.set_label("Mean bias (nats)", fontsize=SA, labelpad=0)
    fig.add_artist(
        FancyBboxPatch(
            (14.0 / FW, 5.62 / 10.1),
            0.3 / FW,
            0.3 / 10.1,
            boxstyle="round,pad=0,rounding_size=0.002",
            transform=fig.transFigure,
            fc="white",
            ec="#CFC8BB",
            lw=0.0,
            hatch="////",
        )
    )
    fig.text(14.45 / FW, 5.76 / 10.1, "unattainable", fontsize=SA, color=GREY, ha="left", va="center")
    b_est = ["PYM", UNS, "CWJ", "JVHW", "Chao–Shen", "Plug-in"]
    ROW2 = 4.18
    top_legend(fig, [key(PROPOSED, proposed=True)] + [key(e) for e in b_est], 4.92, x0=1.0, x1=17.0)
    head(fig, 0.05, ROW2, "b", "Held-out simulated tasks")
    ax = panel(fig, 1.26, 1.05, 4.84, 2.92)
    x = np.array(D["heldout_bins"])
    f = lambda e: arr([D["heldout_rmse"][e]])[0]
    for e in b_est[::-1]:
        series(ax, x, f(e), e)
    series(ax, x, f(PROPOSED), PROPOSED, proposed=True)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1k"])
    ax.set_xlim(-3.05, 3.05)
    ylog(ax, [0.01, 0.1, 1], (0.011, 9.5))
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
    frameless(ax)
    ax.set_xlabel(r"Undersampling ratio $n/e^{H}$")
    ax.set_ylabel("RMSE (nats)")
    head(fig, 6.45, ROW2, "c", "Leave one family out")
    ax = panel(fig, 8.15, 1.05, 3.95, 2.52)
    L = pd.DataFrame(D["one_family_left_out"]).sort_values("best_baseline").reset_index(drop=True)
    fam = {
        "dirichlet": "Dirichlet",
        "zipf": "Zipf",
        "geom": "geometric",
        "lognormal": "log-normal",
        "uniform": "uniform",
        "twolevel": "two-level",
        "pareto": "Pareto",
        "py": "Pitman–Yor",
        "cutoff": "cut-off",
    }
    bands(ax, range(len(L)))
    for k, r in L.iterrows():
        gradseg(ax, min(r["full"], r["held_out"]), r["best_baseline"], k, tint(OC, 0.5), "#C9C2B6", logx=False)
        ax.scatter([r["best_baseline"]], [k], s=SC_B, color="#857E73", edgecolor="white", lw=1.5, zorder=4)
        ax.scatter([r["full"]], [k], s=SC_B * 1.15, color=OC, edgecolor="white", lw=1.5, zorder=5)
        ax.scatter([r["held_out"]], [k], s=SC_B * 1.15, facecolor="none", edgecolor=OD, lw=2.6, zorder=6)
    ax.set_yticks(range(len(L)))
    ax.set_yticklabels([fam[v] for v in L["family"]])
    ax.set_ylim(len(L) - 0.5, -0.5)
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    frameless(ax, grid="x")
    ax.set_xlabel("RMSE (nats)")
    fig.legend(
        handles=[
            dot(OC, "full prior", ms=14),
            dot("none", "held out", ms=14, mec=OD, mew=2.6),
            dot("#857E73", "best classical", ms=14),
        ],
        loc="center left",
        bbox_to_anchor=(6.72 / FW, 3.83 / 10.1),
        ncol=3,
        handletextpad=-0.1,
        borderaxespad=0.0,
        columnspacing=0.45,
        fontsize=ST,
    )
    head(fig, 12.4, ROW2, "d", "Mean absolute bias")
    ax = panel(fig, 14.2, 1.05, 3.65, 2.92)
    ee = [PROPOSED, "PYM", NSB, UNS, "CWJ", "JVHW", "Chao–Shen"]
    mb = [np.nanmean(np.abs(arr(D["zipf_bias"][e]))) for e in ee]
    order = np.argsort(mb)
    for k, i in enumerate(order):
        own = ee[i] == PROPOSED
        figstyle.gbar(ax, k, mb[i], 0.7, COL[ee[i]], base=0.0, z=3, horizontal=True, a0=0.45)
        ax.text(
            mb[i] + 0.012,
            k,
            f"{mb[i]:.3f}",
            va="center",
            fontsize=SA,
            color=OD if own else INK,
            fontweight="bold" if own else "normal",
        )
    ax.set_yticks(range(len(ee)))
    ax.set_yticklabels(["FP-PFN" if ee[i] == PROPOSED else lab(ee[i]) for i in order])
    highlight(ax)
    ax.set_ylim(len(ee) - 0.45, -0.55)
    ax.set_xlim(0, max(mb) * 1.3)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6"])
    frameless(ax, grid="x")
    ax.set_xlabel("Mean |bias| (nats)")
    return fig


# ---------------------------------------------------------------- figure 4
def fig4():
    fig = plt.figure(figsize=(FW, 10.1))
    ROW1, ROW2 = 9.02, 4.28
    SH4 = [NSB, "PYM", UNS, "CWJ", "Chao–Shen"]
    top_legend(
        fig,
        [
            key(PROPOSED, "FP-PFN, stream mode", proposed=True),
            Line2D([], [], color=OC, lw=3.6, ls=(0, (1.2, 1.1)), label="FP-PFN, i.i.d. mode"),
        ]
        + [key(e) for e in SH4],
        9.82,
    )
    for letter, name, k, x0, xa, w in (
        ("a", "RMSE on windows", "fig4_rmse", 0.05, 1.2, 4.5),
        ("b", "Mean bias on windows", "fig4_bias", 6.0, 7.2, 4.1),
    ):
        head(fig, x0, ROW1, letter, name)
        ax = panel(fig, xa, 5.72, w, 3.02)
        for e in SH4[::-1]:
            series(ax, ns, D[k][e], e)
        ax.plot(ns, D[k]["iid"], color=OC, lw=3.6, ls=(0, (1.2, 1.1)), zorder=8)
        series(ax, ns, D[k][PROPOSED], PROPOSED, proposed=True)
        logx_ns(ax)
        if k == "fig4_rmse":
            ci = np.array(D["fig4_ci_proposed"])
            ax.fill_between(ns, ci[:, 0], ci[:, 1], color=OC, alpha=0.14, lw=0, zorder=1)
            ylog(ax, [0.2, 0.3, 0.5, 1, 2, 3], (0.185, 3.3))
            ax.set_ylabel("RMSE (nats)")
        else:
            ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
            ax.set_ylim(-2.25, 0.35)
            ax.set_yticks([-2, -1.5, -1, -0.5, 0])
            ax.set_yticklabels(["−2", "−1.5", "−1", "−0.5", "0"])
            ax.set_ylabel("Mean bias (nats)")
        frameless(ax)
        ax.set_xlabel("Window length $n$")
    head(fig, 0.05, ROW2, "c", "Order z-score")
    ax = panel(fig, 1.2, 1.05, 4.5, 3.0)
    pos = np.arange(len(ns))
    hs = []
    for md, c, off, name in (
        ("random tokens", "#8F887C", -0.2, "random order"),
        ("contiguous window", COL[UNS], 0.2, "contiguous"),
    ):
        data = [np.clip(np.array(D["fig4_z"][md][str(n)]), 0.1, 60) for n in ns]
        vp = ax.violinplot([np.log10(d) for d in data], positions=pos + off, widths=0.39, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(tint(c, 0.45))
            b.set_edgecolor(c)
            b.set_linewidth(1.5)
            b.set_alpha(1)
        ax.scatter(
            pos + off,
            [np.log10(np.median(d)) for d in data],
            s=SC_B * 0.8,
            color=c,
            edgecolor="white",
            lw=1.5,
            zorder=5,
        )
        hs.append(dot(c, name, ms=14))
    ax.axhline(np.log10(3), color=AXC, lw=LW_R + 0.4, ls=(0, (4, 2.5)), zorder=4)
    ax.set_yticks(np.log10([0.1, 1, 3, 10, 50]))
    ax.set_yticklabels(["0.1", "1", "3", "10", "50"])
    ax.set_ylim(-1.02, 2.28)
    ax.set_xlim(-0.55, len(ns) - 0.45)
    ax.set_xticks(pos)
    ax.set_xticklabels(XT)
    frameless(ax)
    ax.set_xlabel("Window length $n$")
    ax.set_ylabel("Largest |z|")
    fig.legend(
        handles=hs,
        loc="upper left",
        bbox_to_anchor=(0.95 / FW, 4.12 / 10.1),
        ncol=2,
        handletextpad=0.0,
        borderaxespad=0.0,
        columnspacing=0.8,
        fontsize=ST,
    )
    head(fig, 6.0, ROW2, "d", "RMSE by mode and input")
    ax = panel(fig, 7.2, 1.38, 4.1, 2.68)
    MM = np.array(D["mode_matrix"]["test"])
    cm = LinearSegmentedColormap.from_list("m", ["#FAF2ED", "#E0B4A9", "#8A2A35"])
    tiles(
        ax,
        MM,
        cm,
        0.3,
        1.35,
        fmt=lambda v: f"{v:.2f}",
        gap=0.06,
        rad=0.07,
        fs=SZ + 1,
        bold=lambda i, j: MM[i, j] <= MM[:, j].min() + 1e-9,
    )
    ax.set_xticks(range(3))
    ax.set_xticklabels(["i.i.d.\nsets", "random\norder", "corpus\nwindows"])
    ax.set_yticks(range(2))
    ax.set_yticklabels(["i.i.d.\nmode", "stream\nmode"])
    fig.text(9.25 / FW, 0.12 / 10.1, "Input type", fontsize=SZ, color=INK, ha="center", va="bottom")
    head(fig, 11.55, ROW1, "e", "RMSE by test corpus")
    ax = panel(fig, 15.32, 1.62, 2.53, 7.12)
    items = sorted(D["fig4_corpus"].items(), key=lambda kv: kv[1]["best_rmse"])
    for k in range(0, len(items), 2):
        ax.axhspan(k - 0.5, k + 0.5, xmin=-3.74 / 2.53, color=BAND, lw=0, zorder=0, clip_on=False)
    for k, (d, v) in enumerate(items):
        gradseg(ax, v["best_rmse"], v["proposed"], k, "#C9C2B6", tint(OC, 0.5), lw=11, cap="butt")
        ax.plot([v["best_rmse"]] * 2, [k - 0.24, k + 0.24], color="#403E3C", lw=6, solid_capstyle="round", zorder=4)
        ax.scatter([v["proposed"]], [k], s=SC_O * 1.2, color=OC, edgecolor="white", lw=1.8, zorder=5)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([sp(CSHORT.get(d, d)) for d, _ in items])
    xlog(ax, [0.3, 0.5, 1, 2], (0.24, 2.7))
    ax.set_ylim(len(items) - 0.5, -0.5)
    frameless(ax, grid="x")
    ax.set_xlabel("RMSE (nats)")
    fig.legend(
        handles=[dot(OC, "FP-PFN", ms=16), dot("#403E3C", "best competitor", "|", 20, mec="#403E3C", mew=6)],
        loc="center right",
        bbox_to_anchor=(17.9 / FW, 0.28 / 10.1),
        ncol=2,
        handletextpad=0.2,
        columnspacing=1.0,
        borderaxespad=0,
    )
    return fig


# ---------------------------------------------------------------- figure 5
def fig5():
    fig = plt.figure(figsize=(FW, 9.9))
    H_ = 9.9
    ROW1, ROW2 = 9.45, 4.42
    R = D["inputs_and_learners"]
    cT, cF, cS = OD, "#CF8877", "#55514D"

    def rows(ax, items, lim, ticks):
        """One row per variant; dashed lines mark the first one."""
        bands(ax, range(len(items)))
        for sk, c, name in (("test", cT, "test"), ("confirmation", cF, "confirmation")):
            v = np.array([R[k][sk] for _, k in items])
            ax.plot([v[0]] * 2, [-0.5, len(v) - 0.5], color=c, lw=LW_R + 0.6, ls=(0, (4, 2.5)), zorder=2)
            for i, x in enumerate(v):
                ax.plot([v[0], x], [i, i], color=tint(c, 0.6), lw=6, zorder=3, solid_capstyle="butt")
            ax.scatter(v, range(len(v)), s=SC_O, color=c, edgecolor="white", lw=1.8, zorder=5)
            ax.text(v[0], -0.62, name, color=c, fontsize=SA, ha="center", va="bottom", fontweight="bold")
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([a for a, _ in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        frameless(ax, grid="x")
        ax.set_xlabel("RMSE (nats)")

    head(fig, 0.05, ROW1, "a", "Input groups")
    rows(
        panel(fig, 2.62, 5.98, 3.55, 2.95),
        [
            ("full", "inputs|full"),
            ("no thinning", "inputs|no thinning features"),
            ("no thinning, PYM", "inputs|fingerprint only"),
            ("classical only", "inputs|classical estimates only"),
            ("no classical", "inputs|no classical estimates"),
            ("no center", "inputs|no center"),
        ],
        (0.60, 1.06),
        [0.6, 0.7, 0.8, 0.9, 1.0],
    )
    head(fig, 6.55, ROW1, "b", "Learners")
    rows(
        panel(fig, 8.55, 5.98, 3.2, 2.95),
        [
            ("LightGBM", "learner|lgbm"),
            ("LightGBM ×4", "learner|four lgbm models"),
            ("HistGB", "learner|hgb"),
            ("MLP", "learner|mlp"),
        ],
        (0.56, 1.0),
        [0.6, 0.7, 0.8, 0.9],
    )
    head(fig, 12.1, ROW1, "c", "Training tasks")
    ax = panel(fig, 13.3, 5.98, 4.6, 3.2)
    sizes = sorted({int(k.split("|")[1]) for k in R if k.startswith("tasks")})
    for sk, c, name, mk, dy in (
        ("heldout", cS, "simulated", "s", 0.058),
        ("test", cT, "test", "D", 0.055),
        ("confirmation", cF, "confirmation", "o", 0.118),
    ):
        V = np.array([[R[f"tasks|{s}|{sd}"][sk] for sd in (0, 1)] for s in sizes])
        ax.fill_between(sizes, V.min(1), V.max(1), color=c, alpha=0.2, lw=0, zorder=2)
        series(ax, sizes, V.mean(1), None, c=c, marker=mk, ls="-", lw=3.2, ms=11)
        ax.text(
            sizes[-1],
            V.mean(1)[-1] + (dy if sk != "heldout" else -dy),
            name,
            color=c,
            fontsize=SA,
            va="center",
            ha="right",
            fontweight="bold",
        )
    ax.set_xscale("log")
    ax.set_xticks([1000, 4000, 16000, 44136])
    ax.set_xticklabels(["1k", "4k", "16k", "44k"])
    ax.minorticks_off()
    ax.margins(x=0.06)
    ax.set_ylim(0.44, 1.08)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    frameless(ax)
    ax.set_xlabel("Training tasks (i.i.d.)")
    ax.set_ylabel("RMSE (nats)")
    head(fig, 0.05, ROW2, "d", "Interval coverage")
    ax = panel(fig, 1.2, 1.05, 4.97, 3.13)
    C_ = pd.DataFrame(D["coverage"])
    ax.axhline(0.9, color=INK, lw=LW_R + 0.6, ls=(0, (4, 2.5)), zorder=3)
    for st, md, c, name, mk, dy in (
        ("confirmation", "iid sample", cF, "confirmation", "o", -0.006),
        ("test_iid", "iid sample", cT, "test", "D", 0.004),
        ("test_stream", "contiguous window", "#4C8DB0", "windows", "s", -0.012),
        ("test_stream", "random tokens", cS, "random order", "X", 0.012),
    ):
        g = C_[(C_["set"] == st) & (C_["mode"] == md)].sort_values("n")
        series(ax, g["n"], g["coverage"], None, c=c, marker=mk, ls="-", lw=3.0, ms=11)
        ax.text(
            39000, g["coverage"].iloc[-1] + dy, name, color=c, fontsize=ST, va="center", ha="left", fontweight="bold"
        )
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(XT)
    ax.minorticks_off()
    ax.set_xlim(82, 5.4e5)
    ax.set_ylim(0.685, 1.015)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    frameless(ax)
    ax.set_xlabel("Sample size $n$", x=0.34)
    ax.set_ylabel("Interval coverage")
    head(fig, 6.55, ROW2, "e", "Known $K$, confirmation set")
    ax = panel(fig, 7.75, 1.05, 4.0, 3.13)
    F_ = D["confirmation_rmse"]
    aK = "NSB (alphabet K)"
    for e, c, mk, ls in (
        ("Chao–Shen", None, None, "-"),
        (NSB, None, None, "--"),
        (aK, "#A88CBC", "s", "-"),
        (PROPOSED, None, None, "-"),
    ):
        series(ax, ns, F_[e], e, c=c, marker=mk, ls=ls)
    series(ax, ns, F_[PROPOSED_K], PROPOSED_K, proposed=True)
    logx_ns(ax)
    ylog(ax, [0.1, 0.3, 1, 3], (0.032, 21))
    ax.text(95, 0.088, "FP-PFN+$K$", fontsize=SA, color=OD, fontweight="bold", ha="left", va="center")
    frameless(ax)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("RMSE (nats)")
    ax.legend(
        handles=[key("Chao–Shen"), key(PROPOSED, "FP-PFN"), key(NSB), key(aK, c="#A88CBC", marker="s", ls="-")],
        loc="upper right",
        bbox_to_anchor=(1.02, 1.03),
        handlelength=1.3,
        handletextpad=0.35,
        labelspacing=0.12,
        borderaxespad=0.0,
        fontsize=ST,
    )
    RT = D["runtime"]
    keys = sorted(
        [PROPOSED, UNS, "PYM", "NSB (Chao1 K)", "JVHW", "Zhang", "CWJ", "Chao–Shen"], key=lambda k: -RT[k]["1000"]
    )
    head(fig, 12.1, ROW2, "f", "Computing time")
    ax = panel(fig, 14.6, 1.05, 3.25, 2.75)
    bands(ax, range(len(keys)))
    for i, k in enumerate(keys):
        a1, a2 = RT[k]["1000"], RT[k]["30000"]
        c = COL.get(k, GREY)
        gradseg(ax, a1, a2, i, tint(c, 0.35), tint(c, 0.7))
        ax.scatter([a2], [i], s=SC_B * 0.75, color=c, lw=0, zorder=5)
        ax.scatter([a1], [i], s=SC_O * 1.15, facecolor="none", edgecolor=c, lw=2.8, zorder=4)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lab(k) for k in keys])
    highlight(ax)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    xlog(ax, [0.01, 1, 100], (0.011, 620), ["0.01", "1", "100"])
    ax.set_xticks([0.1, 10], minor=True)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    frameless(ax, grid="x")
    ax.set_xlabel("Time per sample (ms)", ha="right", x=1.0)
    fig.legend(
        handles=[dot("none", "$n$ = 1k", ms=16, mec=INK, mew=2.6), dot(INK, "$n$ = 30k", ms=11)],
        loc="center right",
        bbox_to_anchor=(17.9 / FW, 4.04 / H_),
        ncol=2,
        handletextpad=0.0,
        borderaxespad=0.0,
        columnspacing=0.8,
        fontsize=ST,
    )
    return fig


# ---------------------------------------------------------------- figure 6
def fig6():
    fig = plt.figure(figsize=(FW, 10.1))
    ROW1, ROW2 = 9.02, 4.28
    lns = np.array(D["lang_ns"])
    xt = ["100", "", "500", "", "2k", "", "10k", ""]
    top_legend(
        fig,
        [
            key(PROPOSED, proposed=True),
            key(PROPOSED_K, proposed=True),
            key(UNS),
            key("PYM"),
            key("CWJ"),
            key(NSB),
            key("Plug-in"),
        ],
        9.82,
    )
    head(fig, 0.05, ROW1, "a", "Mean bias by language")
    ax = panel(fig, 1.35, 5.72, 4.5, 3.02)
    ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e in (UNS, PROPOSED):
        B = np.array(D["lang_bias"][e])
        for r in B:
            ax.plot(lns, r, color=COL[e], lw=1.4, alpha=0.33, zorder=2)
        series(
            ax,
            lns,
            np.median(B, 0),
            e,
            proposed=e == PROPOSED,
            lw=None if e == PROPOSED else 3.4,
            z=8 if e != PROPOSED else None,
        )
    logx_ns(ax, xt, lns)
    ax.set_ylim(-1.95, 0.12)
    ax.set_yticks([-1.5, -1, -0.5, 0])
    ax.set_yticklabels(["−1.5", "−1", "−0.5", "0"])
    frameless(ax)
    ax.set_xlabel("Words sampled $n$")
    ax.set_ylabel("Mean bias (nats)")
    head(fig, 6.2, ROW1, "b", "RMSE over languages")
    ax = panel(fig, 7.45, 5.72, 4.3, 3.02)
    for e in ("Plug-in", "CWJ", NSB, "PYM", UNS):
        series(ax, lns, D["lang_rmse"][e], e)
    series(ax, lns, D["lang_rmse"][PROPOSED], PROPOSED, proposed=True)
    logx_ns(ax, xt, lns)
    ylog(ax, [0.03, 0.1, 0.3, 1, 3], (0.025, 4.2))
    frameless(ax)
    ax.set_xlabel("Words sampled $n$")
    ax.set_ylabel("RMSE (nats)")
    km = D["kmer"]["1000"]
    k = np.array(km["k"])
    Ht = np.array(km["H"])
    head(fig, 0.05, ROW2, "d", "Entropy of " + sp("E. coli") + " $k$-mers")
    ax = panel(fig, 1.35, 1.05, 4.5, 3.0)
    ax.set_ylim(0, 19)
    figstyle.grad_under(ax, k, Ht, GREY, base=0, a_top=0.16, a_bot=0.0)
    ax.plot(k, Ht, color=INK, lw=3.8, zorder=3)
    ax.plot(k, np.log(4.0) * k, color=GREY, lw=2.2, ls=(0, (4, 2.5)), zorder=2)
    for e, dx in (("Plug-in", 0.0), (UNS, -0.13), (PROPOSED, 0.13)):
        ax.errorbar(k + dx, km[e], yerr=km[e + "_sd"], fmt="none", ecolor=COL[e], elinewidth=2.4, zorder=4)
        ax.scatter(
            k + dx,
            km[e],
            s=SC_B * (0.8 if e == PROPOSED else 0.62),
            marker=MARK[e],
            color=COL[e],
            edgecolor="white",
            lw=1.0,
            zorder=5,
        )
    ax.text(9.55, 16.4, "uniform $k$-mers", fontsize=ST, color=GREY, ha="right", va="center")
    ax.annotate(
        "true entropy",
        (9.6, 12.72),
        (11.45, 9.75),
        fontsize=ST,
        color=INK,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=1.8, shrinkA=3, shrinkB=1, relpos=(0.32, 1)),
    )
    ax.set_xticks(k)
    ax.set_xlim(2.5, 13.6)
    ax.set_yticks([0, 5, 10, 15])
    frameless(ax)
    ax.set_xlabel("$k$-mer length $k$")
    ax.set_ylabel("Entropy (nats)")
    head(fig, 6.2, ROW2, "e", "Mean bias at $n$ = 1k")
    ax = panel(fig, 7.45, 1.05, 4.3, 3.0)
    ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e in ("CWJ", UNS, NSB):
        series(ax, k, np.array(km[e]) - Ht, e)
    series(ax, k, np.array(km[PROPOSED_K]) - Ht, PROPOSED_K, proposed=True, z=7, lw=3.2, ms=8.5)
    series(ax, k, np.array(km[PROPOSED]) - Ht, PROPOSED, proposed=True, ms=10)
    ax.set_xticks(k)
    ax.set_xlim(2.5, 13.6)
    ax.set_ylim(-2.5, 2.05)
    ax.set_yticks([-2, -1, 0, 1, 2])
    frameless(ax)
    ax.set_xlabel("$k$-mer length $k$")
    ax.set_ylabel("Mean bias (nats)")
    head(fig, 12.1, ROW1, "c", "Words needed by language")
    LN = D["lang_nneeded"]
    ls_ = sorted(LN, key=lambda l: LN[l][PROPOSED][0])
    ax = panel(fig, 14.0, 1.62, 3.85, 7.12)
    for i in range(0, len(ls_), 2):
        ax.axhspan(i - 0.5, i + 0.5, xmin=-1.85 / 3.85, color=BAND, lw=0, zorder=0, clip_on=False)
    for i, l in enumerate(ls_):
        o, u, q = LN[l][PROPOSED][0], LN[l][UNS][0], LN[l][NSB]
        gradseg(ax, o, u, i, tint(OC, 0.55), tint(COL[UNS], 0.45), lw=8)
        ax.scatter(
            [q[0]],
            [i],
            s=SC_B * 0.8,
            marker=">" if q[1] == "above" else "D",
            facecolor="white",
            edgecolor=COL[NSB],
            lw=2.4,
            zorder=3,
        )
        ax.scatter([u], [i], s=SC_B, marker="s", color=COL[UNS], edgecolor="white", lw=1.5, zorder=4)
        ax.scatter([o], [i], s=SC_O * 0.95, color=OC, edgecolor="white", lw=1.6, zorder=5)
    ax.set_yticks(range(len(ls_)))
    ax.set_yticklabels([LNAME[l] for l in ls_])
    ax.set_ylim(len(ls_) - 0.5, -0.5)
    xlog(ax, [1000, 3000, 10000, 20000], (780, 26500), ["1k", "3k", "10k", "20k+"])
    frameless(ax, grid="x")
    ax.set_xlabel("Words for RMSE ≤ 0.1 nats", ha="right", x=1.0)
    fig.legend(
        handles=[
            dot(OC, "FP-PFN", ms=16),
            dot(COL[UNS], "Unseen", "s", 13.5),
            dot("white", "NSB, true $K$", "D", 12.5, mec=COL[NSB], mew=2.4),
        ],
        loc="center right",
        bbox_to_anchor=(17.95 / FW, 0.28 / 10.1),
        ncol=3,
        handletextpad=0.1,
        columnspacing=0.6,
        borderaxespad=0,
    )
    return fig


# ---------------------------------------------------------------- figure 1, overview of the method
W, H = 180.0, 88.0
C = dict(
    prior="#7C5A93",
    sim="#47598A",
    data="#3A7564",
    tok="#403E3C",
    fp="#B4543C",
    lc="#BC862F",
    order="#4C8DB0",
    classical="#5B4270",
    center="#55514D",
    corr="#25426F",
    out="#A63A40",
)
TOKPAL = ["#47598A", "#6BA3BD", "#5F9C88", "#D1A24C", "#B95450", "#8C6C9E", "#84995C", "#C98359", "#6B665F", "#C68E97"]
fig = ax = None


def gbox(x, y, w, h, c, r=1.6, top=0.03, bot=0.15, lw=2.4, shadow=True, z=1):
    if shadow:
        for k in range(1, 7):
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.16 * k, y - 0.2 * k),
                    w,
                    h,
                    boxstyle=f"round,pad=0,rounding_size={r}",
                    fc=(0.05, 0.07, 0.12, 0.016),
                    ec="none",
                    zorder=z - 0.2,
                )
            )
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=c, lw=lw, zorder=z + 0.2)
    ax.add_patch(p)
    g = np.linspace(0, 1, 256)[:, None]
    cm = LinearSegmentedColormap.from_list("g", [tint(c, bot), tint(c, top)])
    im = ax.imshow(
        g, extent=(x, x + w, y, y + h), origin="lower", cmap=cm, aspect="auto", zorder=z, interpolation="bicubic"
    )
    im.set_clip_path(p)
    BOXES.append((x, y, w, h))


def pill(x, y, num, text, c):
    ax.add_patch(Circle((x + 2.0, y), 1.9, fc=c, ec="none", zorder=5))
    ax.text(
        x + 2.0, y - 0.05, str(num), ha="center", va="center", color="white", fontsize=SA, fontweight="bold", zorder=6
    )
    ax.text(x + 4.9, y, text, ha="left", va="center", color=c, fontsize=SZ, fontweight="bold", zorder=6)


def strip(x, y, cols, s=2.2, gap=0.36, z=4):
    for i, cc in enumerate(cols):
        ax.add_patch(
            FancyBboxPatch(
                (x + i * (s + gap), y),
                s,
                s,
                boxstyle="round,pad=0,rounding_size=0.42",
                fc=cc,
                ec="white",
                lw=0.8,
                zorder=z,
            )
        )


def arrow(p0, p1, c=INK, lw=3.0, z=7):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=0.85,head_width=0.5",
            color=c,
            lw=lw,
            zorder=z,
            mutation_scale=20,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
            joinstyle="miter",
        )
    )


def rounded_path(pts, r=1.2):
    """Polyline with rounded corners (quadratic Bézier at each corner)."""
    verts, codes = [pts[0]], [MPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = map(np.array, (pts[i - 1], pts[i], pts[i + 1]))
        u1 = (p1 - p0) / np.linalg.norm(p1 - p0)
        u2 = (p2 - p1) / np.linalg.norm(p2 - p1)
        verts += [tuple(p1 - r * u1), tuple(p1), tuple(p1 + r * u2)]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(pts[-1])
    codes.append(MPath.LINETO)
    return MPath(verts, codes)


def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.patch.set_alpha(0)
    return a


def bare(a, keep=("left", "bottom"), lw=1.7):
    for s, sp_ in a.spines.items():
        sp_.set_visible(s in keep)
        sp_.set_color(GREY)
        sp_.set_linewidth(lw)


def tree(x0, y0, sc, cc):
    pts = [(0, 0), (-2.2, -3.0), (2.2, -3.0), (-3.3, -6.0), (-1.1, -6.0), (1.1, -6.0), (3.3, -6.0)]
    for a_, b_ in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        ax.plot(
            [x0 + sc * pts[a_][0], x0 + sc * pts[b_][0]],
            [y0 + sc * pts[a_][1], y0 + sc * pts[b_][1]],
            color=cc,
            lw=2.2,
            zorder=5,
            solid_capstyle="round",
        )
    for i, (px, py) in enumerate(pts):
        ax.add_patch(
            Circle(
                (x0 + sc * px, y0 + sc * py),
                0.86 if i < 3 else 0.68,
                fc="white" if i < 3 else cc,
                ec=cc,
                lw=1.9,
                zorder=6,
            )
        )


def tags(names, x, y, x1, c, h=4.8, gap=1.2, step=6.2, fc=None, pad=3.0):
    """Rounded labels in rows between x and x1, starting at height y."""
    rnd = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    xx = x
    for s in names:
        t = ax.text(0, 0, s, fontsize=ST)
        bb = t.get_window_extent(renderer=rnd)
        t.remove()
        wd = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0] + pad
        if xx + wd > x1:
            xx = x
            y -= step
        ax.add_patch(
            FancyBboxPatch(
                (xx, y), wd, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc or "white", ec=c, lw=1.7, zorder=5
            )
        )
        ax.text(xx + wd / 2, y + h / 2, s, fontsize=ST, color=INK if fc else c, ha="center", va="center", zorder=6)
        xx += wd + gap


def draw_method(out=None):
    global fig, ax, BOXES
    BOXES = []
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_aspect("equal")
    rng = np.random.default_rng(3)
    TOP = 84.8
    T = lambda x, y, s, fs=ST, c=INK, **k: ax.text(
        x, y, s, fontsize=fs, color=c, zorder=6, **{"va": "center", "ha": "left", **k}
    )
    # 1 task prior
    gbox(1.5, 39.0, 48.0, TOP - 39.0, C["prior"])
    pill(2.7, TOP - 3.4, 1, "Task prior", C["prior"])
    a = inset(6.2, 45.4, 13.8, 29.6)
    r = np.arange(1, 2001)
    shapes = [
        r**-1.1,
        (r + 8.0) ** -1.6,
        0.993**r,
        np.sort(np.exp(1.4 * rng.standard_normal(2000)))[::-1],
        np.r_[np.full(60, 30.0), np.full(1940, 1.0)],
    ]
    for q, cc in zip(shapes, [C["prior"], C["sim"], C["order"], C["lc"], C["fp"]]):
        a.loglog(r, q / q.sum(), color=cc, lw=3.2, solid_capstyle="round")
    a.set_xticks([])
    a.set_yticks([])
    a.minorticks_off()
    bare(a)
    a.set_xlabel("Rank", fontsize=ST, color=GREY, labelpad=4)
    a.set_ylabel("Probability", fontsize=ST, color=GREY, labelpad=4)
    processes = [
        ("i.i.d.", [0, 1, 0, 2, 5, 0, 1, 4]),
        ("topic blocks", [1, 2, 0, 1, 3, 5, 3, 4]),
        ("local vocabularies", [7, 6, 6, 6, 9, 8, 8, 8]),
        ("copying", [0, 3, 3, 3, 1, 1, 4, 4]),
    ]
    for i, (nm, cols) in enumerate(processes):
        yy = 73.0 - i * 9.0
        T(22.4, yy, nm)
        strip(22.4, yy - 5.0, [TOKPAL[k] for k in cols], s=2.45, gap=0.4)
    # 2 simulate
    gbox(52.5, 39.0, 29.5, TOP - 39.0, C["sim"])
    pill(53.7, TOP - 3.4, 2, "Simulate", C["sim"])
    a = inset(54.6, 67.4, 13.0, 9.0)
    q = np.sort(rng.dirichlet(np.full(12, 0.6)))[::-1]
    a.bar(np.arange(12), q, color=[tint(C["sim"], 1 - 0.06 * k) for k in range(12)], width=0.78)
    a.axis("off")
    T(70.2, 71.6, r"law $q$", SA)
    arrow((61.1, 66.8), (61.1, 62.6), c=C["sim"], lw=2.6)
    strip(54.6, 58.6, [TOKPAL[k] for k in (3, 4, 0, 1, 0, 1, 4, 2, 1, 5)], s=2.2, gap=0.33)
    T(54.6, 55.2, r"sample $x_1,\dots,x_n$", SA)
    T(54.6, 48.4, "true target", SA, C["sim"], fontweight="bold")
    T(54.6, 43.4, r"$H(q)=-\Sigma_k\,q_k\log q_k$", ST, C["sim"])
    # real sample
    gbox(1.5, 1.5, 80.5, 33.5, C["data"])
    T(3.8, 31.4, "Real sample from a discrete source", SZ, C["data"], fontweight="bold")
    tags(
        ["words", "species", r"$k$-mers", "pixel patterns", "code tokens", "chords", "clonotypes"],
        3.8,
        22.8,
        80.0,
        C["data"],
        fc=tint(C["data"], 0.14),
    )
    n_tok = int((79.6 - 3.8 + 0.42) // (2.7 + 0.42))
    strip(3.8, 9.6, [TOKPAL[k] for k in rng.choice(8, n_tok)], s=2.7, gap=0.42)
    T(3.8, 5.6, r"observed tokens $x_1,\dots,x_n$", SA)
    # 3 features
    X3, W3, TT = 86.5, 51.5, 79.0
    gbox(X3, 1.5, W3, TT - 1.5, C["tok"], top=0.02, bot=0.07)
    pill(X3 + 1.2, TT - 3.4, 3, "Invariant features", C["tok"])
    hs = [15.6, 15.6, 18.6, 17.4]
    y0 = TT - 6.6
    cards = [
        (C["fp"], "Fingerprint", [r"$f_j$ = # categories", r"seen $j$ times"]),
        (C["lc"], "Thinning curve", [r"$\hat H_{\rm plug}$ and $K_{\rm obs}$ at", r"$n,\ n/2,\ n/4,\ n/8$"]),
        (C["order"], "Order features", [r"$z=(\bar T_\pi - T)\,/\,s_\pi$", "vs random orders"]),
        (C["classical"], "Classical estimators", []),
    ]
    Y = []
    for h, (cc, ttl, sub) in zip(hs, cards):
        y0 -= h
        Y.append(y0)
        gbox(X3 + 1.4, y0, W3 - 2.8, h, cc, r=1.2, top=0.03, bot=0.12, lw=2.0, shadow=False, z=2)
        T(X3 + 3.0, y0 + h - 2.9, ttl, SA + 1, cc, fontweight="bold")
        for j, s_ in enumerate(sub):
            T(X3 + 3.0, y0 + h - 7.9 - j * 4.5, s_)
        y0 -= 1.15
    XI = X3 + 32.2
    a = inset(XI, Y[0] + 4.6, 16.0, 9.4)
    a.bar(
        np.arange(1, 9), [46, 21, 12, 8, 5, 4, 3, 2], color=[tint(C["fp"], 1 - 0.09 * k) for k in range(8)], width=0.76
    )
    a.set_xticks([1, 2, 4, 8])
    a.tick_params(labelsize=ST, length=0, colors=GREY, pad=3)
    a.set_yticks([])
    bare(a, ("bottom",))
    a.set_xlim(0.4, 8.6)
    a = inset(XI + 1.6, Y[1] + 2.2, 14.2, 11.2)
    a.plot([1 / 8, 1 / 4, 1 / 2, 1], [2.1, 2.75, 3.3, 3.75], "-o", color=C["lc"], lw=3.2, ms=9, mfc="white", mew=2.6)
    a.plot([1, 2.2], [3.75, 4.15], ":", color=C["lc"], lw=3.0)
    a.scatter([2.2], [4.15], marker="*", s=300, color=C["lc"], zorder=5, clip_on=False)
    a.set_xscale("log")
    a.set_xticks([])
    a.set_yticks([])
    a.minorticks_off()
    bare(a)
    T(XI + 0.6, Y[1] + 7.8, r"$\hat H$", c=GREY, ha="right")
    seq = [0, 0, 1, 0, 2, 2, 3, 2, 4, 4]
    s_t, g_t = 1.72, 0.27
    xs = X3 + W3 - 2.9 - 10 * (s_t + g_t) + g_t
    y0 = Y[2]
    T(xs, y0 + 15.7, "contiguous", c=GREY)
    strip(xs, y0 + 11.1, [TOKPAL[k] for k in seq], s=s_t, gap=g_t)
    for k in (1, 2, 3, 4):
        ax.plot([xs + k * 2 * (s_t + g_t) - g_t / 2] * 2, [y0 + 10.5, y0 + 13.4], color=INK, lw=2.0, zorder=6)
    T(xs, y0 + 7.2, "permuted", c=GREY)
    strip(xs, y0 + 2.6, [TOKPAL[k] for k in (3, 0, 4, 2, 0, 1, 2, 0, 4, 2)], s=s_t, gap=g_t)
    tags(
        ["Chao–Shen", "Unseen", "JVHW", "CWJ", "NSB", "PYM", "+ 6 more"],
        X3 + 2.8,
        Y[3] + 7.4,
        X3 + W3 - 1.9,
        C["classical"],
        h=4.3,
        gap=0.9,
        step=5.6,
        pad=2.3,
    )
    # 4-6 center, corrector, estimate
    RX, RW = 142.5, 32.8
    cx = RX + RW / 2
    b4, b5, b6 = 57.0, 29.2, 1.5
    gbox(RX, b4, RW, TT - b4, C["center"])
    pill(RX + 1.2, TT - 3.4, 4, "Robust center", C["center"])
    ax.plot([cx - 9.5, cx + 9.5], [67.4] * 2, color=GREY, lw=2.2, zorder=5, solid_capstyle="round")
    for v, al in ((-7.0, 0.45), (-0.8, 1.0), (6.6, 0.45)):
        ax.scatter([cx + v], [67.4], s=300, color=C["classical"], alpha=al, zorder=6, edgecolor="white", linewidth=1.6)
    ax.plot([cx - 0.8] * 2, [64.6, 70.2], color=C["out"], lw=3.6, zorder=7, solid_capstyle="round")
    T(cx, 60.6, r"$m$ = median of 3", ha="center")
    gbox(RX, b5, RW, 23.8, C["corr"])
    pill(RX + 1.2, b5 + 20.4, 5, "Corrector", C["corr"])
    for k, x0 in enumerate((RX + 7.0, RX + 17.0)):
        tree(x0, b5 + 15.8, 1.05, tint(C["corr"], 1 - 0.25 * k))
    T(RX + 23.6, b5 + 12.6, r"$+\cdots$", SZ, C["corr"])
    T(cx, b5 + 4.6, r"$\hat\Delta=f_\theta(\cdot)$", SA, ha="center")
    gbox(RX, b6, RW, 23.7, C["out"])
    pill(RX + 1.2, b6 + 20.3, 6, "Estimate", C["out"])
    T(cx, b6 + 13.8, r"$\hat H = m + \hat\Delta$", SZ + 1, ha="center", fontweight="bold")
    ax.plot([cx - 12, cx + 12], [b6 + 7.6] * 2, color=tint(C["out"], 0.35), lw=11, solid_capstyle="round", zorder=5)
    ax.plot([cx - 7.5, cx + 7.5], [b6 + 7.6] * 2, color=C["out"], lw=11, solid_capstyle="round", zorder=6)
    ax.scatter([cx], [b6 + 7.6], s=230, color="white", edgecolor=C["out"], linewidth=3, zorder=7)
    T(cx, b6 + 3.1, "conformal interval", c=C["out"], ha="center")
    # arrows between the boxes
    y5 = b5 + 11.9
    arrow((49.5, 62.0), (52.5, 62.0), c=C["prior"])
    arrow((82.0, 62.0), (X3, 62.0), c=C["sim"])
    arrow((82.0, 18.0), (X3, 18.0), c=C["data"])
    arrow((X3 + W3, 68.0), (RX, 68.0), c=C["tok"])
    arrow((X3 + W3, y5), (RX, y5), c=C["tok"])
    arrow((cx, b4), (cx, b5 + 23.8), c=C["center"])
    arrow((cx, b5), (cx, b6 + 23.7), c=C["corr"])
    # training target: dashed route into the corrector
    xr, yt = 178.6, 86.6
    ax.add_patch(
        PathPatch(
            rounded_path([(67.2, TOP), (67.2, yt), (xr, yt), (xr, y5), (177.0, y5)], r=1.3),
            fc="none",
            ec=C["prior"],
            lw=2.8,
            ls=(0, (4, 2.6)),
            zorder=7,
            capstyle="round",
        )
    )
    arrow((177.6, y5), (RX + RW, y5), c=C["prior"], lw=2.8)
    T(X3 + W3 / 2 + 20, 82.7, r"training target $\Delta = H(q) - m$", c=C["prior"], ha="center", style="italic")
    if out:
        fig.savefig(out, dpi=220)
    return fig


if __name__ == "__main__":
    for name, f in (
        ("Fig1_method.png", draw_method),
        ("Fig2_benchmark.png", fig2),
        ("Fig3_regimes.png", fig3),
        ("Fig4_streams.png", fig4),
        ("Fig5_components.png", fig5),
        ("Fig6_applications.png", fig6),
    ):
        fg = f()
        fg.savefig(name, dpi=220)
        plt.close(fg)
        print("saved", name)
