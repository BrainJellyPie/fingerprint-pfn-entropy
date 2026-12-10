"""Draw the figures of the article from fig_data.json (python plot_figures.py fig_data.json).
Needs matplotlib, numpy and pandas, with figstyle.py next to this file; the Inter font is recommended.
Figures are drawn 18 in wide and scaled to the 183 mm page width."""
import sys, json, pathlib, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, LinearSegmentedColormap, Normalize
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import figstyle as FS
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else HERE / "fig_data.json")); ns = np.array(D["ns"])

# ---------------------------------------------------------------- sizes and colours
SZ, SA, ST, SL = 23, 21, 20, 29          # base (titles, labels, series), annotation/legend, ticks, panel letters
LW_O, LW_B, LW_R = 3.4, 2.2, 1.5         # ours, baselines, reference lines
MS_O, MS_B = 9.5, 6.5                    # marker sizes
SC_O, SC_B = 170, 120                    # scatter sizes
INK, GREY, GRID, AXC = "#1E293B", "#64748B", "#E5E9F0", "#475569"
OC, OD, OL = FS.OURS, "#9D174D", "#F9A8D4"   # ours colour, dark ours, light ours
def setup():
    FS.setup()
    mpl.rcParams.update({"font.size": SZ, "axes.titlesize": SZ, "axes.labelsize": SZ, "legend.fontsize": SA, "xtick.labelsize": ST, "ytick.labelsize": ST,
                         "axes.titlelocation": "left", "axes.titleweight": "normal", "axes.titlepad": 9, "axes.labelpad": 6, "xtick.major.pad": 5, "ytick.major.pad": 5,
                         "legend.handletextpad": 0.45, "legend.columnspacing": 1.1, "legend.labelspacing": 0.28, "legend.borderaxespad": 0.15, "legend.handlelength": 1.7,
                         "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white"})
setup()
OURS = "Fingerprint-PFN"
SHORT = {'BCI tree species': 'BCI tree species', 'Bach chorale chords': 'Bach chorale chords', 'E. coli genome 11-mers': 'E. coli 11-mers', 'E. coli genome 8-mers': 'E. coli 8-mers',
         'E. coli protein 3-mers': 'E. coli protein 3-mers', 'Fashion-MNIST 4x4 patches': 'Fashion-MNIST patches', 'Words (Arabic)': 'Arabic words', 'Words (French)': 'French words',
         'Words (Russian)': 'Russian words', 'Words (Turkish)': 'Turkish words', 'B. subtilis genome 11-mers': 'B. subtilis 11-mers', 'B. subtilis genome 8-mers': 'B. subtilis 8-mers',
         'B. subtilis protein 3-mers': 'B. subtilis protein 3-mers', 'Yeast chr. IV 10-mers': 'Yeast 10-mers', 'Yeast chr. IV 7-mers': 'Yeast 7-mers', 'Yeast protein 2-mers': 'Yeast protein 2-mers',
         'Yeast protein 3-mers': 'Yeast protein 3-mers'}
CSHORT = {'Austen, Persuasion': 'Austen, Persuasion', 'Austen, Sense and Sensibility': 'Austen, Sense & Sens.', 'Bryant, Stories': 'Bryant, Stories', 'E. coli genome 8-mer stream': 'E. coli genome 8-mers',
          'E. coli proteome 3-mer stream': 'E. coli proteome 3-mers', "Edgeworth, Parent's Assistant": "Edgeworth, Parent's Asst.", 'matplotlib identifiers': 'matplotlib code',
          'pandas identifiers': 'pandas code', 'scikit-learn identifiers': 'scikit-learn code'}
LNAME = {'ar': 'Arabic', 'cs': 'Czech', 'da': 'Danish', 'de': 'German', 'el': 'Greek', 'en': 'English', 'es': 'Spanish', 'fa': 'Persian', 'fi': 'Finnish', 'fr': 'French', 'he': 'Hebrew',
         'hu': 'Hungarian', 'id': 'Indonesian', 'it': 'Italian', 'ko': 'Korean', 'nl': 'Dutch', 'pl': 'Polish', 'pt': 'Portuguese', 'ro': 'Romanian', 'ru': 'Russian', 'sv': 'Swedish',
         'tr': 'Turkish', 'vi': 'Vietnamese'}
LBL = {OURS: 'Fingerprint-PFN (ours)', 'NSB (oracle K)': 'NSB, true K', 'Unseen (VV)': 'Unseen', 'PYM': 'PYM', 'CWJ': 'CWJ', 'JVHW': 'JVHW', 'Chao–Shen': 'Chao–Shen', 'Plug-in': 'Plug-in'}
SHOW = ['NSB (oracle K)', 'Unseen (VV)', 'PYM', 'CWJ', 'JVHW', 'Chao–Shen', 'Plug-in']
XT = ["100", "300", "1k", "3k", "10k", "30k"]

def tint(c, a):
    r = np.array(to_rgb(c)); return tuple(1 - a * (1 - r))
def mix(c0, c1, t):
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1)); return tuple((1 - t) * a + t * b)
def frameless(ax, grid="y"):
    """no box: bottom axis line only, light gridlines, no y tick marks."""
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXC); ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(axis="x", length=5, width=1.4, color=AXC); ax.tick_params(axis="y", length=0)
    if grid in ("y", "both"): ax.yaxis.grid(True, color=GRID, lw=1.1)
    if grid in ("x", "both"): ax.xaxis.grid(True, color=GRID, lw=1.1)
    ax.set_axisbelow(True)
def nospines(ax):
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
def line(ax, x, y, c, ours=False, ls="-", marker="o", label=None, z=None, mfc="white", lw=None, ms=None, alpha=1.0):
    return FS.glow(ax, x, y, c, lw=lw or (LW_O if ours else LW_B), ms=MS_O if (ms is None and ours) else (ms if ms is not None else MS_B), ls=ls,
                   z=z or (8 if ours else 5), marker=marker, mfc=mfc, label=label, alpha=alpha)
def gradseg(ax, x0, x1, y, c0, c1, lw=7, z=2, logx=True, n=48, alpha=1.0):
    """horizontal connector whose colour runs from c0 (at x0) to c1 (at x1)."""
    xs = np.geomspace(x0, x1, n) if (logx and x0 > 0 and x1 > 0) else np.linspace(x0, x1, n)
    pts = np.c_[xs, np.full(n, y)]; segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, colors=[mix(c0, c1, t) for t in np.linspace(0, 1, n - 1)], linewidths=lw, capstyle="round", zorder=z, alpha=alpha); ax.add_collection(lc)
def tiles(ax, M, cmap, vmin, vmax, fmt=None, gap=0.07, rad=0.16, fs=SA, dark=None, bold_rows=(), origin="upper", hatch_nan=True):
    norm = Normalize(vmin, vmax); R_, C_ = M.shape
    for i in range(R_):
        for j in range(C_):
            v = M[i, j]; xy = (j - 0.5 + gap / 2, i - 0.5 + gap / 2)
            if not np.isfinite(v):
                if hatch_nan: ax.add_patch(FancyBboxPatch(xy, 1 - gap, 1 - gap, boxstyle=f"round,pad=0,rounding_size={rad}", fc="white", ec="#D5DCE5", lw=0.0, hatch="////", zorder=1))
                continue
            ax.add_patch(FancyBboxPatch(xy, 1 - gap, 1 - gap, boxstyle=f"round,pad=0,rounding_size={rad}", fc=cmap(norm(v)), ec="white", lw=0.6, zorder=2))
            if fmt:
                dk = bool(dark(norm(v))) if dark is not None else False
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=fs, color="white" if dk else INK, fontweight="bold" if i in bold_rows else "normal", zorder=3)
    ax.set_xlim(-0.5, C_ - 0.5); ax.set_ylim((R_ - 0.5, -0.5) if origin == "upper" else (-0.5, R_ - 0.5)); nospines(ax)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
def letters(fig, axes, labels, dy=0.004, gap_px=14):
    """panel letters at the top-left of each panel (axes, y tick labels, y label, titles), level with its title; a left title that would touch the letter is moved right."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W_, H_ = fig.bbox.width, fig.bbox.height
    for ax, s in zip(axes, labels):
        ext = [ax.get_window_extent(r)]; yb = ax.yaxis.get_tightbbox(r)
        if yb is not None and yb.width > 0: ext.append(yb)
        for t_ in (ax.title, ax._left_title, ax._right_title):
            if t_.get_text(): ext.append(t_.get_window_extent(r))
        x0 = min(e.x0 for e in ext) / W_; y1 = max(e.y1 for e in ext) / H_
        t = fig.text(x0, y1 + dy, s, fontsize=SL, fontweight="bold", color=INK, ha="left", va="top")
        lt = ax._left_title
        if lt.get_text():
            lb = t.get_window_extent(r); tb = lt.get_window_extent(r)
            if lb.x1 + gap_px > tb.x0 and tb.y0 < lb.y1 and tb.y1 > lb.y0:
                axw = ax.get_window_extent(r).width; lt.set_x(lt.get_position()[0] + (lb.x1 + gap_px - tb.x0) / axw)
def label_width_in(fig, labels, size):
    r = fig.canvas.get_renderer(); w = 0
    for s in labels:
        t = fig.text(0, 0, s, fontsize=size); w = max(w, t.get_window_extent(r).width); t.remove()
    return w / fig.dpi
def logx_ns(ax, labels=XT, xs=ns):
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(labels); ax.minorticks_off(); ax.margins(x=0.045)
def ylog(ax, ticks):
    ax.set_yscale("log"); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()

_HAS_IT = any(("Inter" in f.name) and f.style == "italic" for f in mpl.font_manager.fontManager.ttflist)
if _HAS_IT: mpl.rcParams["mathtext.it"] = "Inter:italic"
def sp(s):
    """species names in italics."""
    if not _HAS_IT: return s
    for g_ in ("E. coli", "B. subtilis"): s = s.replace(g_, r"$\mathit{" + g_.replace(" ", r"\ ") + "}$")
    return s
def bottom_legend(fig, ax, handles, ncol, pad=0.006, **kw):
    """legend centred under a panel, just below its x-axis label."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); xb = ax.xaxis.get_tightbbox(r); yb = ax.yaxis.get_tightbbox(r); pos = ax.get_position()
    x0 = min(pos.x0, yb.x0 / fig.bbox.width) if yb is not None and yb.width > 0 else pos.x0
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=((x0 + pos.x1) / 2, xb.y0 / fig.bbox.height - pad), ncol=ncol, **kw)
RANK_CM = LinearSegmentedColormap.from_list("rk", ["#831843", "#DB2777", "#F9A8D4", "#FCE7F3", "#F8FAFC"])

# ---------------------------------------------------------------- figure 2
def fig2():
    fig = plt.figure(figsize=(18, 9.7))
    gL = GridSpec(2, 2, figure=fig, left=0.062, right=0.56, top=0.84, bottom=0.08, hspace=0.55, wspace=0.33)
    wl_c = label_width_in(fig, [LBL[r] for r in SHOW[:-1]], ST) + 0.2
    gB2 = GridSpec(1, 2, figure=fig, left=0.006 + wl_c / 18, right=0.56, top=gL[1, 0].get_position(fig).y1, bottom=0.08, wspace=0.30, width_ratios=[1.05, 0.95])
    ax = fig.add_subplot(gL[0, 0])
    for e in SHOW: line(ax, ns, D["fig2_rmse"][e], FS.COL[e], ls="--" if e == "NSB (oracle K)" else "-")
    ci = np.array(D["fig2_ci_ours"]); ax.fill_between(ns, ci[:, 0], ci[:, 1], color=OC, alpha=0.16, lw=0, zorder=2)
    line(ax, ns, D["fig2_rmse"][OURS], OC, ours=True)
    logx_ns(ax); ylog(ax, [0.03, 0.1, 0.3, 1, 3]); frameless(ax); ax.set_xlabel("Sample size $n$"); ax.set_ylabel("RMSE (nats)"); ax.set_title("RMSE")
    A = [ax]
    ax = fig.add_subplot(gL[0, 1]); ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e in SHOW[:-1]: line(ax, ns, D["fig2_bias"][e], FS.COL[e], ls="--" if e == "NSB (oracle K)" else "-")
    line(ax, ns, D["fig2_bias"][OURS], OC, ours=True)
    logx_ns(ax); frameless(ax); ax.set_xlabel("Sample size $n$"); ax.set_ylabel("Mean bias (nats)"); ax.set_title("Mean bias"); A.append(ax)
    ax = fig.add_subplot(gB2[0, 0]); rows = [OURS] + SHOW[:-1]
    M = np.array([[D["fig2_rank"][str(n)][e] for n in ns] for e in rows])
    tiles(ax, M, RANK_CM, 1, 9, fmt=lambda v: f"{v:.1f}", dark=lambda t: t < 0.3, bold_rows=(0,))
    ax.set_xticks(range(len(ns))); ax.set_xticklabels(XT); ax.set_yticks(range(len(rows))); ax.set_yticklabels(["FP-PFN"] + [LBL[r] for r in rows[1:]])
    ax.get_yticklabels()[0].set_color(OC); ax.get_yticklabels()[0].set_fontweight("bold"); ax.set_xlabel("Sample size $n$"); ax.set_title("Mean rank"); A.append(ax)
    ax = fig.add_subplot(gB2[0, 1]); Sd = pd.DataFrame(D["fig2_savings"]); Sd = Sd[Sd["n"] <= 10000]; rng = np.random.default_rng(0); xs = sorted(Sd["n"].unique())
    ax.axhline(1, color=AXC, lw=LW_R, zorder=1)
    for i, n in enumerate(xs):
        g = Sd[Sd["n"] == n]; fv = g["factor"].values; ok = np.isfinite(fv); cen = (g["censored"] == "above").values; bel = (g["censored"] == "below").values; jx = i + rng.uniform(-0.2, 0.2, len(g)); med = float(np.median(np.where(bel, 0.0, fv)))
        FS.gbar(ax, i, med - 1.0, 0.62, OC, base=1.0, z=2, a0=0.10, a1=0.45)
        ax.scatter(jx[ok & ~cen], fv[ok & ~cen], s=SC_B * 0.8, color=tint(OC, 0.7), edgecolor="white", lw=1.2, zorder=4)
        ax.scatter(jx[cen], fv[cen], s=SC_B, marker="^", color=tint(OC, 0.7), edgecolor="white", lw=1.2, zorder=4)
        ax.scatter(jx[bel], np.full(int(bel.sum()), 0.6), s=SC_B, marker="v", color=tint(OC, 0.7), edgecolor="white", lw=1.2, zorder=4)
        ax.plot([i - 0.31, i + 0.31], [med, med], color=OD, lw=LW_O, zorder=5, solid_capstyle="round")
        ax.text(i, 24.0, f"{med:.1f}", ha="center", va="center", fontsize=SA, color=OD, fontweight="bold")
    ax.set_yscale("log"); ax.set_ylim(0.4, 36); ax.set_xlim(-0.55, len(xs) - 0.45); ax.set_xticks(range(len(xs))); ax.set_xticklabels(XT[:5])
    ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off(); frameless(ax)
    ax.set_xlabel("Sample size $n$"); ax.set_ylabel("Sample size ratio"); ax.set_title("Sample size factor"); A.append(ax)
    Fo = D["forest"]; labs = [sp(SHORT[r["data"]]) for r in Fo]; wl = label_width_in(fig, labs, ST) + 0.22
    left_e = 0.56 + 0.025 + wl / 18; ax = fig.add_axes([left_e, 0.14, 0.992 - left_e, 0.84 - 0.14])
    y = 0; lab = []; ticks = []; heads = []
    for grp, head in (("held-out test", "Test"), ("fresh confirmation", "Confirmation")):
        rows_ = sorted([r for r in Fo if r["set"] == grp], key=lambda r: r["ratio"]); heads.append((y, head)); y += 1.05
        for r in rows_:
            win = r["hi"] < 1; loss = r["lo"] > 1; c = OC if win else ("#334155" if loss else "#94A3B8")
            gradseg(ax, r["lo"], r["hi"], y, tint(c, 0.25), tint(c, 0.6), lw=7, z=3)
            ax.scatter([r["ratio_nsb_oracle"]], [y], s=SC_B * 0.85, marker="D", facecolor="white", edgecolor="#7C3AED", lw=1.8, zorder=4)
            ax.scatter([r["ratio"]], [y], s=SC_O, color=c, edgecolor="white", lw=1.8, zorder=5)
            ticks.append(y); lab.append(sp(SHORT[r["data"]])); y += 1
        y += 0.45
    for yy, head in heads: ax.text(-wl / (0.992 - left_e) / 18, yy, head, transform=ax.get_yaxis_transform(), fontsize=SA, fontweight="bold", color=INK, va="center", ha="left")
    ax.axvline(1, color=AXC, lw=LW_R, zorder=1); ax.set_xscale("log"); ax.set_xlim(0.36, 5.4); ax.set_ylim(y - 0.55, -0.6)
    ax.set_yticks(ticks); ax.set_yticklabels(lab); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"]); ax.minorticks_off()
    frameless(ax, grid="x"); ax.set_xlabel("RMSE ratio, FP-PFN / other"); ax.set_title("RMSE ratio by data set")
    bottom_legend(fig, ax, [Line2D([], [], marker="o", ls="", ms=13, color=OC, label="vs best competitor"), Line2D([], [], marker="D", ls="", ms=10, mfc="white", mec="#7C3AED", mew=1.8, label="vs NSB, true K")],
                  ncol=2, handletextpad=0.25, columnspacing=1.0)
    A.append(ax)
    hs = [Line2D([], [], color=OC, lw=4.4, label="Fingerprint-PFN")] + [Line2D([], [], color=FS.COL[e], lw=2.8, ls="--" if e == "NSB (oracle K)" else "-", label=LBL[e]) for e in SHOW]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.052, 0.997), ncol=4, columnspacing=1.6, handlelength=1.9)
    letters(fig, A, "abcde"); return fig

# ---------------------------------------------------------------- figure 3
def fig3():
    fig = plt.figure(figsize=(18, 9.6))
    est = [OURS, "PYM", "NSB (oracle K)", "Unseen (VV)", "CWJ"]; nm = {OURS: "FP-PFN", "PYM": "PYM", "NSB (oracle K)": "NSB, true K", "Unseen (VV)": "Unseen", "CWJ": "CWJ"}
    gT = GridSpec(1, 5, figure=fig, left=0.062, right=0.918, top=0.862, bottom=0.585, wspace=0.17)
    gB = GridSpec(1, 3, figure=fig, left=0.062, right=0.992, top=0.42, bottom=0.10, wspace=0.40, width_ratios=[1.12, 1.25, 0.86])
    s_ = np.array(D["phase_s"]); r_ = np.array(D["phase_r"]); vmax = 1.5; A = []
    for i, e in enumerate(est):
        ax = fig.add_subplot(gT[0, i]); B = np.array([[np.nan if v is None else v for v in row] for row in D["phase_bias"][e]])
        sm = tiles(ax, B, FS.DIVERGE, -vmax, vmax, gap=0.09, rad=0.12, origin="lower")
        mabs = np.nanmean(np.abs(B))
        ax.set_title(nm[e], color=OC if e == OURS else INK, fontweight="bold" if e == OURS else "normal")
        ax.set_title(f"{mabs:.3f}", loc="right", fontsize=SA, color=OD if e == OURS else GREY, fontweight="bold" if e == OURS else "normal")
        xt_ = [k for k, v in enumerate(r_) if abs(np.log10(v) - round(np.log10(v))) < 1e-6 and 0.05 < v < 50]; ax.set_xticks(xt_); ax.set_xticklabels([f"{r_[k]:g}" for k in xt_])
        yt = list(range(0, len(s_), 2)); ax.set_yticks(yt); ax.set_yticklabels([f"{s_[k]:.1f}" for k in yt] if i == 0 else [])
        if i == 0: ax.set_ylabel("Exponent $s$")
        if i == 2: ax.set_xlabel(r"Undersampling ratio $n/e^{H}$")
        A.append(ax)
    cax = fig.add_axes([0.928, 0.605, 0.011, 0.257]); cb = fig.colorbar(sm, cax=cax, ticks=[-1.5, -0.75, 0, 0.75, 1.5]); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=ST, length=0)
    cb.set_label("Mean bias (nats)", fontsize=SZ)
    fig.text(0.062, 0.985, "", fontsize=SZ, color=INK, ha="left", va="top")
    fig.add_artist(FancyBboxPatch((0.745, 0.953), 0.012, 0.024, boxstyle="round,pad=0,rounding_size=0.002", transform=fig.transFigure, fc="white", ec="#C3CCD8", lw=0.0, hatch="////"))
    fig.text(0.762, 0.965, "unattainable", fontsize=SA, color=GREY, ha="left", va="center")
    # f
    ax = fig.add_subplot(gB[0, 0]); x = np.array(D["heldout_bins"])
    for e in ["Plug-in", "Chao–Shen", "JVHW", "CWJ", "Unseen (VV)", "PYM"]:
        line(ax, x, np.array([np.nan if v is None else v for v in D["heldout_rmse"][e]]), FS.COL[e])
    line(ax, x, np.array([np.nan if v is None else v for v in D["heldout_rmse"][OURS]]), OC, ours=True)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1k"]); ax.margins(x=0.035)
    ylog(ax, [0.01, 0.1, 1]); ax.set_ylim(3e-5, 9); frameless(ax); ax.set_xlabel(r"Undersampling ratio $n/e^{H}$"); ax.set_ylabel("RMSE (nats)"); ax.set_title("Held-out simulated tasks")
    ax.legend(handles=[Line2D([], [], color=OC, lw=4, label="Fingerprint-PFN")] + [Line2D([], [], color=FS.COL[e], lw=2.8, label={"Unseen (VV)": "Unseen", "CWJ": "CWJ"}.get(e, e)) for e in ["PYM", "Unseen (VV)", "CWJ", "JVHW", "Chao–Shen", "Plug-in"]],
              loc="lower left", ncol=2, handlelength=0.9, columnspacing=0.5, labelspacing=0.12, borderaxespad=0.05); A.append(ax)
    # g LOFO
    ax = fig.add_subplot(gB[0, 1]); L = pd.DataFrame(D["lofo"]); fam_lbl = {"dirichlet": "Dirichlet", "zipf": "Zipf", "geom": "geometric", "lognormal": "log-normal", "uniform": "uniform", "twolevel": "two-level", "pareto": "Pareto", "py": "Pitman–Yor", "cutoff": "cut-off"}
    L = L.sort_values("best_baseline"); xi = np.arange(len(L)); w = 0.27
    for j, (col, c, lab) in enumerate((("best_baseline", "#94A3B8", "best classical"), ("held_out", tint(OC, 0.55), "FP-PFN, family held out"), ("full", OC, "FP-PFN, full prior"))):
        for k, v in enumerate(L[col].values): FS.gbar(ax, xi[k] + (j - 1) * w, v, w * 0.9, c, base=0.0, z=3, a0=0.4)
        ax.bar([0], [0], color=c, label=lab)
    ax.set_xlim(-0.55, len(L) - 0.45); ax.set_ylim(0, L[["best_baseline", "held_out", "full"]].values.max() * 1.33); ax.set_xticks(xi)
    ax.set_xticklabels([fam_lbl[f] for f in L["family"]], rotation=40, ha="right", rotation_mode="anchor"); frameless(ax); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("RMSE (nats)"); ax.set_title("Leave one family out")
    ax.legend(loc="upper left", ncol=1, handlelength=0.9, handletextpad=0.4, borderaxespad=0.0); A.append(ax)
    # h
    ax = fig.add_subplot(gB[0, 2]); ee = [OURS, "PYM", "NSB (oracle K)", "Unseen (VV)", "CWJ", "JVHW", "Chao–Shen"]
    mb = [np.nanmean(np.abs(np.array([[np.nan if v is None else v for v in row] for row in D["phase_bias"][e]]))) for e in ee]; order = np.argsort(mb)[::-1]
    for k, i in enumerate(order): FS.gbar(ax, k, mb[i], 0.64, FS.COL[ee[i]] if ee[i] != OURS else OC, base=0.0, z=3, horizontal=True, a0=0.35)
    ax.set_yticks(range(len(ee))); ax.set_yticklabels(["FP-PFN" if ee[i] == OURS else {"NSB (oracle K)": "NSB, true K", "CWJ": "CWJ", "Unseen (VV)": "Unseen"}.get(ee[i], ee[i]) for i in order]); ax.set_ylim(-0.6, len(ee) - 0.4)
    for k, i in enumerate(order): ax.text(mb[i] + 0.012, k, f"{mb[i]:.3f}", va="center", fontsize=SA, color=OD if ee[i] == OURS else INK, fontweight="bold" if ee[i] == OURS else "normal")
    ax.set_xlim(0, max(mb) * 1.28); ax.set_xticks([0, 0.2, 0.4, 0.6]); frameless(ax, grid="x"); ax.set_xlabel("Mean |bias| (nats)"); ax.set_title("Mean absolute bias")
    yl = ax.get_yticklabels()
    for t in yl:
        if t.get_text() == "FP-PFN": t.set_color(OC); t.set_fontweight("bold")
    A.append(ax)
    letters(fig, [A[0], A[5], A[6], A[7]], "abcd"); return fig   # one letter for the row of five phase maps (small multiples)

# ---------------------------------------------------------------- figure 4
def fig4():
    fig = plt.figure(figsize=(18, 9.7))
    gL = GridSpec(2, 2, figure=fig, left=0.062, right=0.585, top=0.85, bottom=0.085, hspace=0.56, wspace=0.31)
    SH4 = ["NSB (oracle K)", "PYM", "Unseen (VV)", "CWJ", "Chao–Shen"]; A = []
    ax = fig.add_subplot(gL[0, 0])
    for e in SH4: line(ax, ns, D["fig4_rmse"][e], FS.COL[e], ls="--" if e == "NSB (oracle K)" else "-")
    line(ax, ns, D["fig4_rmse"]["exch"], OC, ls=":", ms=0, lw=2.4, alpha=0.9)
    ci = np.array(D["fig4_ci_ours"]); ax.fill_between(ns, ci[:, 0], ci[:, 1], color=OC, alpha=0.15, lw=0, zorder=2)
    line(ax, ns, D["fig4_rmse"][OURS], OC, ours=True)
    logx_ns(ax); ylog(ax, [0.3, 1, 3]); frameless(ax); ax.set_xlabel("Window length $n$"); ax.set_ylabel("RMSE (nats)"); ax.set_title("RMSE on windows"); A.append(ax)
    ax = fig.add_subplot(gL[0, 1]); ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e in SH4: line(ax, ns, D["fig4_bias"][e], FS.COL[e], ls="--" if e == "NSB (oracle K)" else "-")
    line(ax, ns, D["fig4_bias"]["exch"], OC, ls=":", ms=0, lw=2.4, alpha=0.9)
    line(ax, ns, D["fig4_bias"][OURS], OC, ours=True)
    logx_ns(ax); frameless(ax); ax.set_xlabel("Window length $n$"); ax.set_ylabel("Mean bias (nats)"); ax.set_title("Mean bias on windows"); A.append(ax)
    ax = fig.add_subplot(gL[1, 0]); pos = np.arange(len(ns))
    for k, (md, c, off) in enumerate((("random tokens", "#94A3B8", -0.19), ("contiguous window", FS.COL["Unseen (VV)"], 0.19))):
        data = [np.clip(np.array(D["fig4_z"][md][str(n)]), 0.1, 60) for n in ns]
        vp = ax.violinplot(data, positions=pos + off, widths=0.36, showextrema=False)
        for b in vp["bodies"]: b.set_facecolor(tint(c, 0.5)); b.set_edgecolor(c); b.set_linewidth(1.3); b.set_alpha(0.95)
        ax.scatter(pos + off, [np.median(d) for d in data], s=SC_B * 0.7, color=c, edgecolor="white", lw=1.4, zorder=5, label="contiguous" if k else "random order")
    ylog(ax, [0.3, 1, 3, 10, 30]); ax.axhline(3, color=AXC, lw=LW_R, ls=(0, (4, 3)), zorder=1); ax.set_ylim(0.1, 600); ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_xticks(pos); ax.set_xticklabels(XT); frameless(ax); ax.set_xlabel("Window length $n$"); ax.set_ylabel("Max |order z-score|"); ax.set_title("Order z-score")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.1, borderaxespad=0.0, markerscale=1.3, labelspacing=0.15); A.append(ax)
    ax = fig.add_subplot(gL[1, 1]); MM = np.array(D["mode_matrix"]["test"]); MD = np.array(D["mode_matrix"]["dev"])
    cm = LinearSegmentedColormap.from_list("m", ["#FDF2F8", "#F9A8D4", "#BE185D"]); tiles(ax, MM, cm, 0.3, 1.35, gap=0.06, rad=0.07)
    for i in range(2):
        for j in range(3):
            best = MM[i, j] <= MM[:, j].min() + 1e-9; dark = MM[i, j] > 0.95
            ax.text(j, i, f"{MM[i, j]:.2f}", ha="center", va="center", fontsize=SZ, color="white" if dark else INK, fontweight="bold" if best else "normal", zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(["i.i.d.\nsets", "random\ntokens", "contiguous\nwindows"]); ax.set_yticks(range(2)); ax.set_yticklabels(["i.i.d.\nmode", "stream\nmode"])
    ax.set_xlabel("Input type"); ax.set_title("RMSE by mode and input"); A.append(ax)
    PC = D["fig4_corpus"]; items = sorted(PC.items(), key=lambda kv: kv[1]["best_rmse"]); clab = [sp(CSHORT[d]) for d, _ in items]; wl = label_width_in(fig, clab, ST) + 0.25
    left_e = 0.585 + 0.012 + wl / 18; ax = fig.add_axes([left_e, 0.13, 0.992 - left_e, 0.85 - 0.13])
    for k, (d, v) in enumerate(items):
        gradseg(ax, v["best_rmse"], v["ours"], k, "#CBD5E1", tint(OC, 0.55), lw=8, z=2)
        ax.scatter([v["best_rmse"]], [k], s=SC_B * 1.2, color="#64748B", edgecolor="white", lw=1.6, zorder=4)
        ax.scatter([v["ours"]], [k], s=SC_O * 1.15, color=OC, edgecolor="white", lw=1.8, zorder=5)
    ax.set_yticks(range(len(items))); ax.set_yticklabels(clab); ax.set_xscale("log"); ax.set_xticks([0.3, 0.5, 1, 2]); ax.set_xticklabels(["0.3", "0.5", "1", "2"]); ax.minorticks_off()
    ax.set_xlim(0.2, 3.0); ax.set_ylim(len(items) - 0.45, -0.6); frameless(ax, grid="x"); ax.set_xlabel("RMSE (nats)"); ax.set_title("RMSE by test corpus")
    bottom_legend(fig, ax, [Line2D([], [], marker="o", ls="", ms=14, color=OC, label="FP-PFN"), Line2D([], [], marker="o", ls="", ms=13, color="#64748B", label="best competitor")], ncol=2, handletextpad=0.2, columnspacing=0.9)
    A.append(ax)
    hs = [Line2D([], [], color=OC, lw=4.4, label="Fingerprint-PFN, stream mode"), Line2D([], [], color=OC, lw=2.6, ls=":", label="Fingerprint-PFN, i.i.d. mode")] + \
         [Line2D([], [], color=FS.COL[e], lw=2.8, ls="--" if e == "NSB (oracle K)" else "-", label=LBL[e]) for e in SH4]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.052, 0.997), ncol=4, columnspacing=1.6, handlelength=1.9)
    letters(fig, A, "abcde"); return fig

# ---------------------------------------------------------------- figure 5
def fig5():
    fig = plt.figure(figsize=(18, 10.0))
    g = GridSpec(2, 3, figure=fig, left=0.062, right=0.992, top=0.885, bottom=0.10, hspace=0.66, wspace=0.31)
    R = D["rob"]; cT, cF, cD = OD, "#F472B6", "#94A3B8"; A = []
    def grouped(ax, names, keys, title, ylim):
        x = np.arange(len(names)); w = 0.22
        for j, (sk, c, lab) in enumerate((("test", cT, "test"), ("fresh", cF, "confirmation"))):
            vals = np.array([R[k][sk] for k in keys]); ax.axhline(vals[0], color=c, lw=LW_R, ls=(0, (4, 3)), alpha=0.85, zorder=1)
            for i, v in enumerate(vals): ax.plot([x[i] + (j - 0.5) * w] * 2, [vals[0], v], color=tint(c, 0.7), lw=2.6, zorder=3, solid_capstyle="round")
            ax.scatter(x + (j - 0.5) * w, vals, s=SC_O, color=c, edgecolor="white", lw=1.8, zorder=4, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", rotation_mode="anchor"); ax.set_xlim(-0.55, len(names) - 0.45); ax.set_ylim(*ylim)
        frameless(ax); ax.tick_params(axis="x", length=0); ax.set_ylabel("RMSE (nats)"); ax.set_title(title)
    ax = fig.add_subplot(g[0, 0])
    ab = [("full", "full"), ("no thinning", "no thinning tokens"), ("no thinning, PYM", "fingerprint only"), ("classical only", "bank only"), ("no classical", "no classical bank"), ("no center", "direct target (no centre)")]
    grouped(ax, [a for a, _ in ab], ["ablation|" + k for _, k in ab], "Input groups", (0.38, 1.08))
    A.append(ax)
    ax = fig.add_subplot(g[0, 1]); ar = [("LightGBM", "architecture|lgbm"), ("LightGBM ×4", "architecture|lgbm ensemble x4"), ("HistGB", "architecture|hgb"), ("MLP", "architecture|mlp")]
    grouped(ax, [a for a, _ in ar], [k for _, k in ar], "Learners", (0.38, 0.95)); A.append(ax)
    ax = fig.add_subplot(g[0, 2]); sizes = sorted({int(k.split("|")[1]) for k in R if k.startswith("scaling")})
    for sk, c, lab in (("heldout", "#475569", "synthetic"), ("test", cT, "test"), ("fresh", cF, "confirmation")):
        mu = np.array([np.mean([R[f"scaling|{s}|{sd}"][sk] for sd in (0, 1)]) for s in sizes]); lo = np.array([min(R[f"scaling|{s}|{sd}"][sk] for sd in (0, 1)) for s in sizes]); hi = np.array([max(R[f"scaling|{s}|{sd}"][sk] for sd in (0, 1)) for s in sizes])
        ax.fill_between(sizes, lo, hi, color=c, alpha=0.18, lw=0); line(ax, sizes, mu, c, lw=2.8, ms=7.5)
        ax.text(sizes[-1] * 1.13, mu[-1], lab, color=c, fontsize=SA, va="center", ha="left")
    ax.set_xscale("log"); ax.set_xticks([1000, 4000, 16000, 44000]); ax.set_xticklabels(["1k", "4k", "16k", "44k"]); ax.minorticks_off(); ax.set_xlim(820, 2.6e5); ax.set_ylim(0.38, 1.08)
    frameless(ax); ax.set_xlabel("Training tasks (i.i.d.)"); ax.set_ylabel("RMSE (nats)"); ax.set_title("Training tasks"); A.append(ax)
    ax = fig.add_subplot(g[1, 0]); C_ = pd.DataFrame(D["cov"]); ax.axhline(0.9, color=AXC, lw=LW_R, ls=(0, (5, 3)), zorder=1, label="nominal 90%")
    sty = {("test_iid", "iid sample"): (OC, "test"), ("fresh_iid", "iid sample"): (OD, "confirmation"),
           ("test_stream", "contiguous window"): ("#0284C7", "windows"), ("test_stream", "random tokens"): ("#64748B", "random order")}
    for (st, md), (c, lab) in sty.items():
        gg = C_[(C_["set"] == st) & (C_["mode"] == md)].sort_values("n"); line(ax, gg["n"], gg["coverage"], c, lw=2.6, ms=7, label=lab)
    logx_ns(ax); ax.set_ylim(0.24, 1.06); ax.set_yticks([0.7, 0.8, 0.9, 1.0]); frameless(ax); ax.set_xlabel("Sample size $n$"); ax.set_ylabel("Interval coverage"); ax.set_title("Interval coverage")
    ax.legend(loc="lower right", ncol=2, handlelength=1.1, columnspacing=0.7, labelspacing=0.15, borderaxespad=0.1); A.append(ax)
    ax = fig.add_subplot(g[1, 1]); FR_ = D["fresh_rmse"]
    for e, c, ls, lab in (("Chao–Shen", FS.COL["Chao–Shen"], "-", "Chao–Shen"), ("NSB (oracle K)", "#A78BFA", "--", "NSB, true K"), ("NSB (alphabet K)", "#7C3AED", "-", "NSB, alphabet K"),
                          (OURS, tint(OC, 0.55), ":", "FP-PFN"), ("Fingerprint-PFN+K", OC, "-", "FP-PFN+K")):
        line(ax, ns, FR_[e], c, ours=(e == "Fingerprint-PFN+K"), ls=ls, label=lab)
    logx_ns(ax); ylog(ax, [0.1, 0.3, 1, 3]); ax.set_ylim(0.035, 150); frameless(ax); ax.set_xlabel("Sample size $n$"); ax.set_ylabel("RMSE (nats)"); ax.set_title("Known K, confirmation set")
    ax.legend(loc="upper right", ncol=2, handlelength=1.0, handletextpad=0.3, columnspacing=0.6, labelspacing=0.12, borderaxespad=0.0); A.append(ax)
    RT = D["runtime"]; keys = sorted([OURS, "Unseen (VV)", "PYM", "NSB (Chao1 K)", "JVHW", "Zhang", "CWJ", "Chao–Shen"], key=lambda k: RT[k]["1000"])
    fl = {OURS: "Fingerprint-PFN", "Unseen (VV)": "Unseen", "NSB (Chao1 K)": "NSB, Chao1 K"}; names = [fl.get(k, k) for k in keys]
    wl = label_width_in(fig, names, ST) + 0.22; pe = A[-1].get_position(); left_f = pe.x1 + 0.03 + wl / 18
    ax = fig.add_axes([left_f, pe.y0, 0.992 - left_f, pe.height])
    for i, k in enumerate(keys):
        a1, a2 = RT[k]["1000"], RT[k]["30000"]; c = OC if k == OURS else FS.COL.get(k, "#64748B")
        gradseg(ax, a1, a2, i, tint(c, 0.25), tint(c, 0.7), lw=7, z=2)
        ax.scatter([a1], [i], s=SC_B, color="white", edgecolor=c, lw=2.4, zorder=4); ax.scatter([a2], [i], s=SC_O * 0.9, color=c, edgecolor="white", lw=1.5, zorder=5)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(names)
    for t in ax.get_yticklabels():
        if t.get_text() == "Fingerprint-PFN": t.set_color(OC); t.set_fontweight("bold")
    ax.set_xscale("log"); ax.set_xticks([0.01, 0.1, 1, 10, 100]); ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"]); ax.minorticks_off(); ax.set_xlim(0.006, 700); ax.set_ylim(-0.6, len(keys) - 0.4)
    frameless(ax, grid="x"); ax.set_xlabel("Time per sample (ms)"); ax.set_title("Time per sample")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec="#334155", mew=2.2, label="n = 1k"), Line2D([], [], marker="o", ls="", ms=12, color="#334155", label="n = 30k")],
              loc="upper left", handletextpad=0.2, borderaxespad=0.0, labelspacing=0.15); A.append(ax)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=12, color=c_, label=l_) for c_, l_ in ((cT, "test"), (cF, "confirmation"))],
               loc="upper left", bbox_to_anchor=(0.052, 0.999), ncol=2, handletextpad=0.2, columnspacing=1.4)
    letters(fig, A, "abcdef"); return fig

# ---------------------------------------------------------------- figure 6
def fig6():
    fig = plt.figure(figsize=(18, 9.7))
    gL = GridSpec(2, 2, figure=fig, left=0.062, right=0.595, top=0.925, bottom=0.085, hspace=0.45, wspace=0.31)
    lns = np.array(D["lang_ns"]); xt = ["100", "", "500", "1k", "", "5k", "10k", "20k"]; A = []
    ax = fig.add_subplot(gL[0, 0]); ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for c, col in (("Unseen (VV)", FS.COL["Unseen (VV)"]), (OURS, OC)):
        B = np.array(D["lang_bias"][c])
        for row in B: ax.plot(lns, row, color=col, lw=1.2, alpha=0.32, zorder=2)
        line(ax, lns, np.median(B, 0), col, ours=(c == OURS), lw=None if c == OURS else 2.8)
    logx_ns(ax, xt, lns); frameless(ax); ax.set_xlabel("Words sampled $n$"); ax.set_ylabel("Bias (nats)"); ax.set_title("Mean bias by language")
    ax.legend(handles=[Line2D([], [], color=OC, lw=4, label="Fingerprint-PFN"), Line2D([], [], color=FS.COL["Unseen (VV)"], lw=3, label="Unseen")], loc="lower right", borderaxespad=0.0); A.append(ax)
    ax = fig.add_subplot(gL[0, 1])
    for e in ("Plug-in", "CWJ", "NSB (oracle K)", "PYM", "Unseen (VV)"): line(ax, lns, D["lang_rmse"][e], FS.COL[e], ls="--" if e == "NSB (oracle K)" else "-")
    line(ax, lns, D["lang_rmse"][OURS], OC, ours=True)
    logx_ns(ax, xt, lns); ylog(ax, [0.01, 0.03, 0.1, 0.3, 1, 3]); ax.set_ylim(0.0006, 5); frameless(ax); ax.set_xlabel("Words sampled $n$"); ax.set_ylabel("RMSE (nats)"); ax.set_title("RMSE over languages")
    ax.legend(handles=[Line2D([], [], color=FS.COL[e], lw=2.8, ls="--" if e == "NSB (oracle K)" else "-", label={"NSB (oracle K)": "NSB, true K", "Unseen (VV)": "Unseen"}.get(e, e)) for e in ("Unseen (VV)", "PYM", "NSB (oracle K)", "CWJ", "Plug-in")],
              loc="lower left", ncol=2, handlelength=0.9, columnspacing=0.5, labelspacing=0.12, borderaxespad=0.0); A.append(ax)
    km1 = D["kmer"]["1000"]; k = np.array(km1["k"]); Ht = np.array(km1["H"])
    ax = fig.add_subplot(gL[1, 0])
    ax.plot(k, Ht, color=INK, lw=3.0, zorder=3, label="truth"); FS.grad_under(ax, k, Ht, "#64748B", base=0, a_top=0.16, a_bot=0.0)
    ax.plot(k, np.log(4.0) * k, color=GREY, lw=LW_R, ls=(0, (4, 3)), zorder=2, label="uniform k-mers")
    ax.errorbar(k - 0.12, km1["Unseen (VV)"], yerr=km1["Unseen (VV)_sd"], fmt="s", ms=MS_B + 0.5, color=FS.COL["Unseen (VV)"], mec="white", capsize=0, lw=2, zorder=4, label="Unseen")
    ax.errorbar(k + 0.12, km1[OURS], yerr=km1[OURS + "_sd"], fmt="o", ms=MS_O, color=OC, mec="white", capsize=0, lw=2, zorder=5, label="FP-PFN")
    ax.set_xticks(k); ax.set_xlim(2.4, 13.6); ax.set_ylim(0, 26.5); ax.set_yticks([0, 5, 10, 15, 20]); frameless(ax); ax.set_xlabel("k-mer length $k$"); ax.set_ylabel("Entropy (nats)"); ax.set_title("Entropy of E. coli k-mers")
    ax.legend(loc="upper left", ncol=2, handlelength=1.3, columnspacing=0.8, labelspacing=0.12, borderaxespad=0.0); A.append(ax)
    ax = fig.add_subplot(gL[1, 1]); ax.axhline(0, color=AXC, lw=LW_R, zorder=1)
    for e, c, mk in (("Unseen (VV)", FS.COL["Unseen (VV)"], "s"), ("NSB (oracle K)", "#7C3AED", "D"), ("Fingerprint-PFN+K", OD, "^"), (OURS, OC, "o")):
        line(ax, k, np.array(km1[e]) - Ht, c, ours=(e == OURS), marker=mk, ls="--" if e == "NSB (oracle K)" else "-", mfc=c if e == OURS else "white")
    ax.set_xticks(k); ax.set_xlim(2.4, 13.6); ax.set_ylim(-4.4, 4.2); frameless(ax); ax.set_xlabel("k-mer length $k$"); ax.set_ylabel("Bias at n = 1k (nats)"); ax.set_title("Mean bias at n = 1k")
    ax.legend(handles=[Line2D([], [], color=OC, marker="o", lw=3.4, ms=9, label="FP-PFN"), Line2D([], [], color=OD, marker="^", mfc="white", lw=2.2, ms=9, label="FP-PFN+K"),
                       Line2D([], [], color="#7C3AED", marker="D", mfc="white", ls="--", lw=2.2, ms=8, label="NSB, true K"), Line2D([], [], color=FS.COL["Unseen (VV)"], marker="s", mfc="white", lw=2.2, ms=8, label="Unseen")],
              loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.5, labelspacing=0.12, borderaxespad=0.0); A.append(ax)
    LN = D["lang_nneeded"]; langs = sorted(LN, key=lambda l: LN[l][OURS][0]); wl = label_width_in(fig, [LNAME[l] for l in langs], ST) + 0.25
    left_c = 0.595 + 0.012 + wl / 18; ax = fig.add_axes([left_c, 0.125, 0.992 - left_c, 0.935 - 0.125])
    for i, l in enumerate(langs):
        o = LN[l][OURS][0]; u = LN[l]["Unseen (VV)"][0]; n_ = LN[l]["NSB (oracle K)"]
        gradseg(ax, o, u, i, tint(OC, 0.55), tint(FS.COL["Unseen (VV)"], 0.45), lw=7, z=2)
        ax.scatter([n_[0]], [i], s=SC_B * 0.85, marker=">" if n_[1] == "above" else "D", facecolor="white", edgecolor="#7C3AED", lw=1.8, zorder=3)
        ax.scatter([u], [i], s=SC_B * 1.1, color=FS.COL["Unseen (VV)"], edgecolor="white", lw=1.5, zorder=4); ax.scatter([o], [i], s=SC_O, color=OC, edgecolor="white", lw=1.6, zorder=5)
    ax.set_yticks(range(len(langs))); ax.set_yticklabels([LNAME[l] for l in langs]); ax.set_xscale("log"); ax.set_xlim(700, 30000); ax.set_ylim(len(langs) - 0.5, -0.5)
    ax.set_xticks([1000, 3000, 10000, 20000]); ax.set_xticklabels(["1k", "3k", "10k", "20k+"]); ax.minorticks_off(); frameless(ax, grid="x")
    ax.set_xlabel("Words for RMSE ≤ 0.1 nats"); ax.set_title("Words for RMSE ≤ 0.1 nats")
    bottom_legend(fig, ax, [Line2D([], [], marker="o", ls="", ms=13, color=OC, label="Fingerprint-PFN"), Line2D([], [], marker="o", ls="", ms=12, color=FS.COL["Unseen (VV)"], label="Unseen"),
                            Line2D([], [], marker="D", ls="", ms=9, mfc="white", mec="#7C3AED", mew=1.8, label="NSB, true K")], ncol=3, handletextpad=0.2, columnspacing=0.9)
    A.insert(2, ax)
    letters(fig, A, "abcde"); return fig

# ---------------------------------------------------------------- method figure (schematic)
W, H = 180.0, 80.0
C = dict(prior="#7C3AED", sim="#4F46E5", data="#0D9488", tok="#334155", fp="#E11D48", lc="#D97706", order="#0284C7", bank="#6D28D9", centre="#475569", corr="#1D4ED8", out="#DB2777")
TOKPAL = ["#4F46E5", "#0EA5E9", "#14B8A6", "#F59E0B", "#F43F5E", "#A855F7", "#22C55E", "#FB923C", "#64748B", "#EC4899"]
fig = ax = None
def gbox(x, y, w, h, c, r=1.6, top=0.03, bot=0.15, lw=2.2, shadow=True, z=1):
    if shadow:
        for k in range(1, 7):
            ax.add_patch(FancyBboxPatch((x + 0.16 * k, y - 0.2 * k), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=(0.05, 0.07, 0.12, 0.016), ec="none", zorder=z - 0.2))
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=c, lw=lw, zorder=z + 0.2); ax.add_patch(p)
    g = np.linspace(0, 1, 256)[:, None]; cm = LinearSegmentedColormap.from_list("g", [tint(c, bot), tint(c, top)])
    im = ax.imshow(g, extent=(x, x + w, y, y + h), origin="lower", cmap=cm, aspect="auto", zorder=z, interpolation="bicubic"); im.set_clip_path(p)
    return p
def pill(x, y, num, text, c, fs=SZ):
    ax.add_patch(Circle((x + 1.95, y), 1.8, fc=c, ec="none", zorder=5))
    ax.text(x + 1.95, y - 0.05, str(num), ha="center", va="center", color="white", fontsize=fs - 3, fontweight="bold", zorder=6)
    ax.text(x + 4.6, y, text, ha="left", va="center", color=c, fontsize=fs, fontweight="bold", zorder=6)
def strip(x, y, cols, s=2.0, gap=0.35, z=4):
    for i, cc in enumerate(cols):
        ax.add_patch(FancyBboxPatch((x + i * (s + gap), y), s, s, boxstyle="round,pad=0,rounding_size=0.42", fc=cc, ec="white", lw=0.8, zorder=z))
    return x + len(cols) * (s + gap) - gap
ARROW = "-|>,head_length=0.85,head_width=0.5"
def arrow(p0, p1, c=INK, lw=2.8, z=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=ARROW, color=c, lw=lw, zorder=z, mutation_scale=20, shrinkA=0, shrinkB=0, capstyle="round", joinstyle="miter"))
def rounded_path(pts, r=1.2):
    """polyline with circular-looking rounded corners (quadratic Bézier at each corner)."""
    verts, codes = [pts[0]], [MPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = map(np.array, (pts[i - 1], pts[i], pts[i + 1]))
        u1 = (p1 - p0) / np.linalg.norm(p1 - p0); u2 = (p2 - p1) / np.linalg.norm(p2 - p1)
        verts += [tuple(p1 - r * u1), tuple(p1), tuple(p1 + r * u2)]; codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(pts[-1]); codes.append(MPath.LINETO); return MPath(verts, codes)
def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H]); a.patch.set_alpha(0); return a
def tree(x0, y0, sc, cc):
    pts = [(0, 0), (-2.2, -3.0), (2.2, -3.0), (-3.3, -6.0), (-1.1, -6.0), (1.1, -6.0), (3.3, -6.0)]; ed = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    for a_, b_ in ed: ax.plot([x0 + sc * pts[a_][0], x0 + sc * pts[b_][0]], [y0 + sc * pts[a_][1], y0 + sc * pts[b_][1]], color=cc, lw=1.9, zorder=5, solid_capstyle="round")
    for i, (px, py) in enumerate(pts): ax.add_patch(Circle((x0 + sc * px, y0 + sc * py), 0.8 if i < 3 else 0.62, fc="white" if i < 3 else cc, ec=cc, lw=1.7, zorder=6))
def draw_method(out=None):
    global fig, ax
    fig = plt.figure(figsize=(W / 10, H / 10)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); ax.set_aspect("equal")
    rnd = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    def tw(s, fs, weight="normal"):
        t = ax.text(0, 0, s, fontsize=fs, fontweight=weight); bb = t.get_window_extent(renderer=rnd); t.remove()
        return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
    rng = np.random.default_rng(3); TOP = 77.6
    # 1 task prior --------------------------------------------------
    gbox(1.5, 42.0, 44.0, TOP - 42.0, C["prior"]); pill(2.6, TOP - 2.9, 1, "Task prior", C["prior"])
    ai = inset(7.4, 48.6, 13.8, 19.2); r = np.arange(1, 2001)
    shapes = [r ** -1.1, (r + 8.0) ** -1.6, 0.993 ** r, np.sort(np.exp(1.4 * rng.standard_normal(2000)))[::-1], np.r_[np.full(60, 30.0), np.full(1940, 1.0)]]
    for q, cc in zip(shapes, [C["prior"], C["sim"], C["order"], C["lc"], C["fp"]]): ai.loglog(r, q / q.sum(), color=cc, lw=2.8, solid_capstyle="round")
    ai.set_xticks([]); ai.set_yticks([]); ai.minorticks_off()
    for s_ in ("top", "right"): ai.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ai.spines[s_].set_color(GREY); ai.spines[s_].set_linewidth(1.6)
    ai.set_xlabel("Rank", fontsize=ST, color=GREY, labelpad=2); ai.set_ylabel("Probability", fontsize=ST, color=GREY, labelpad=2)
    procs = [("i.i.d.", [TOKPAL[k] for k in rng.choice(6, 8, p=[.35, .2, .15, .12, .1, .08])]), ("topic blocks", [TOKPAL[k] for k in np.r_[rng.choice([0, 1, 2], 4), rng.choice([3, 4, 5], 4)]]),
             ("local vocabularies", [TOKPAL[k] for k in np.r_[rng.choice([6, 7], 4), rng.choice([8, 9], 4)]]), ("copying", [TOKPAL[k] for k in [0, 3, 3, 3, 1, 1, 4, 4]])]
    for i, (nm, cols) in enumerate(procs):
        yy = 68.4 - i * 6.55; ax.text(24.4, yy, nm, fontsize=ST, color=INK, va="bottom", ha="left", zorder=6); strip(24.4, yy - 2.55, cols, s=2.0, gap=0.36)
    # 2 simulate ----------------------------------------------------
    gbox(48.5, 42.0, 32.5, TOP - 42.0, C["sim"]); pill(49.6, TOP - 2.9, 2, "Simulate", C["sim"])
    bi = inset(51.6, 63.6, 13.0, 7.4); q = np.sort(rng.dirichlet(np.full(12, 0.6)))[::-1]
    bi.bar(np.arange(12), q, color=[tint(C["sim"], 1 - 0.06 * k) for k in range(12)], width=0.78, edgecolor="none"); bi.axis("off")
    ax.text(66.6, 67.3, r"law $q$", fontsize=SA, color=INK, va="center")
    arrow((58.1, 63.2), (58.1, 59.6), c=C["sim"], lw=2.4)
    strip(51.0, 56.0, [TOKPAL[k] for k in rng.choice(6, 11, p=[.35, .2, .15, .12, .1, .08])], s=2.05, gap=0.3)
    ax.text(51.0, 54.4, r"sample $x_1,\dots,x_n$", fontsize=SA, color=INK, va="top")
    ax.text(51.0, 48.9, "true target", fontsize=ST, color=C["sim"], va="center", fontweight="bold")
    ax.text(51.0, 44.6, r"$H(q)=-\Sigma_k\, q_k \log q_k$", fontsize=SA, color=C["sim"], va="center")
    # real data lane --------------------------------------------------
    gbox(1.5, 1.5, 79.5, 36.5, C["data"]); ax.text(3.5, 35.0, "Real sample from a discrete source", fontsize=SZ, color=C["data"], fontweight="bold", va="center")
    xx = 3.6
    for s_ in ["words", "species", "k-mers", "pixel patterns", "code tokens"]:
        wd = tw(s_, ST) + 3.0
        ax.add_patch(FancyBboxPatch((xx, 26.4), wd, 4.6, boxstyle="round,pad=0,rounding_size=2.3", fc=tint(C["data"], 0.14), ec=C["data"], lw=1.6, zorder=4))
        ax.text(xx + wd / 2, 28.7, s_, fontsize=ST, color=INK, ha="center", va="center", zorder=5); xx += wd + 1.4
    n_tok = int((77.0 - 3.6 + 0.4) // (2.45 + 0.4)); strip(3.6, 18.2, [TOKPAL[k] for k in rng.choice(8, n_tok)], s=2.45, gap=0.4)
    ax.text(3.6, 15.4, r"observed tokens $x_1,\dots,x_n$", fontsize=SA, color=INK, va="top")
    ax.text(3.6, 11.0, "", fontsize=ST, color=GREY, va="top")
    ax.text(3.6, 5.0, "", fontsize=SA, color=C["data"], va="center", fontweight="bold")
    # 3 tokens --------------------------------------------------------
    TT = 71.4; gbox(85.0, 1.5, 53.5, TT - 1.5, C["tok"], top=0.02, bot=0.07); pill(86.1, TT - 2.9, 3, "Invariant features", C["tok"])
    ch = 15.0; ys = [TT - 5.9 - ch, TT - 5.9 - 2 * ch - 1.1, TT - 5.9 - 3 * ch - 2.2, TT - 5.9 - 4 * ch - 3.3]
    cards = [(ys[0], C["fp"], "Fingerprint", [r"$f_j$ = # categories", r"seen $j$ times"]), (ys[1], C["lc"], "Thinning curve", [r"$\hat H_{\rm plug}$ and $K_{\rm obs}$ at", r"$n,\ n/2,\ n/4,\ n/8$"]),
             (ys[2], C["order"], "Order features", [r"$z=(\bar T_\pi - T)\,/\,s_\pi$", "vs random orders"]), (ys[3], C["bank"], "Classical estimators", [])]
    for (y0, cc, ttl, sub) in cards:
        gbox(86.5, y0, 50.6, ch, cc, r=1.2, top=0.03, bot=0.12, lw=1.8, shadow=False, z=2)
        ax.text(88.0, y0 + ch - 1.7, ttl, fontsize=SA + 1, color=cc, fontweight="bold", va="top", zorder=6)
        for j, s_ in enumerate(sub): ax.text(88.0, y0 + 6.7 - j * 3.8, s_, fontsize=ST, color=INK, va="center", zorder=6)
    y0 = ys[0]; fi = inset(118.5, y0 + 5.0, 16.4, 7.4); phi = np.array([46, 21, 12, 8, 5, 4, 3, 2])
    fi.bar(np.arange(1, 9), phi, color=[tint(C["fp"], 1 - 0.09 * k) for k in range(8)], width=0.74); fi.set_xticks([1, 2, 4, 8]); fi.tick_params(labelsize=ST, length=0, colors=GREY, pad=2); fi.set_yticks([])
    for s_ in ("top", "right", "left"): fi.spines[s_].set_visible(False)
    fi.spines["bottom"].set_color(GREY); fi.spines["bottom"].set_linewidth(1.4); fi.set_xlim(0.4, 8.6)
    y0 = ys[1]; li = inset(121.0, y0 + 2.0, 14.2, 10.4); xs = np.array([1 / 8, 1 / 4, 1 / 2, 1]); yv = np.array([2.1, 2.75, 3.3, 3.75])
    li.plot(xs, yv, "-o", color=C["lc"], lw=2.8, ms=7.5, mfc="white", mew=2.4); li.plot([1, 2.2], [3.75, 4.15], ":", color=C["lc"], lw=2.6)
    li.scatter([2.2], [4.15], marker="*", s=240, color=C["lc"], zorder=5); li.set_xscale("log"); li.set_xticks([]); li.set_yticks([]); li.minorticks_off()
    for s_ in ("top", "right"): li.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): li.spines[s_].set_color(GREY); li.spines[s_].set_linewidth(1.4)
    ax.text(119.6, y0 + 7.4, r"$\hat H$", fontsize=ST, color=GREY, ha="right", va="center", zorder=6)
    y0 = ys[2]; seq = [0, 0, 1, 0, 2, 2, 3, 2, 4, 4]; sx = 114.4; s_tok, g_tok = 1.85, 0.3
    ax.text(sx, y0 + ch - 1.7, "contiguous", fontsize=ST, color=GREY, va="top", ha="left", zorder=6)
    strip(sx, y0 + 7.1, [TOKPAL[k] for k in seq], s=s_tok, gap=g_tok)
    for k in (1, 2, 3, 4): ax.plot([sx + k * 2 * (s_tok + g_tok) - g_tok / 2] * 2, [y0 + 6.7, y0 + 9.4], color=C["order"], lw=1.8, zorder=6)
    ax.text(sx, y0 + 5.6, "permuted", fontsize=ST, color=GREY, va="top", ha="left", zorder=6)
    strip(sx, y0 + 0.9, [TOKPAL[k] for k in rng.permutation(seq)], s=s_tok, gap=g_tok)
    y0 = ys[3]; xx, yy = 88.0, y0 + 5.4
    for chp in ["Chao–Shen", "CWJ", "NSB", "PYM", "JVHW", "Unseen", "+ 6 more"]:
        wd = tw(chp, ST) + 2.6
        if xx + wd > 135.8: xx = 88.0; yy -= 4.5
        ax.add_patch(FancyBboxPatch((xx, yy), wd, 3.6, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec=C["bank"], lw=1.5, zorder=5))
        ax.text(xx + wd / 2, yy + 1.8, chp, fontsize=ST, color=C["bank"], ha="center", va="center", zorder=6); xx += wd + 1.0
    # 4-6 right column --------------------------------------------------
    RX, RW = 142.0, 33.5; cx = RX + RW / 2
    gbox(RX, 51.0, RW, TT - 51.0, C["centre"]); pill(RX + 1.1, TT - 2.9, 4, "Robust center", C["centre"])
    ax.plot([RX + 2.6, RX + 15.2], [57.6, 57.6], color=GREY, lw=1.8, zorder=5, solid_capstyle="round")
    for v, al in [(RX + 4.2, 0.45), (RX + 8.4, 1.0), (RX + 13.2, 0.45)]: ax.scatter([v], [57.6], s=230, color=C["bank"], alpha=al, zorder=6, edgecolor="white", linewidth=1.5)
    ax.plot([RX + 8.4] * 2, [54.9, 60.3], color=C["out"], lw=3, zorder=7, solid_capstyle="round")
    ax.text(RX + 17.3, 59.4, r"$m$ = median", fontsize=ST, color=INK, va="center"); ax.text(RX + 17.3, 55.7, "of 3 estimators", fontsize=ST, color=INK, va="center")
    gbox(RX, 26.5, RW, 20.5, C["corr"]); pill(RX + 1.1, 44.1, 5, "Corrector", C["corr"])
    for k, x0 in enumerate([RX + 6.0, RX + 15.0]): tree(x0, 39.6, 0.95, tint(C["corr"], 1 - 0.25 * k))
    ax.text(RX + 21.5, 36.3, r"$+\cdots$", fontsize=SZ, color=C["corr"], va="center")
    ax.text(RX + 2.0, 30.0, r"$\hat\Delta=f_\theta(\cdot)$", fontsize=SA, color=INK, va="center")
    gbox(RX, 1.5, RW, 21.0, C["out"]); pill(RX + 1.1, 19.6, 6, "Estimate", C["out"])
    ax.text(cx, 13.3, r"$\hat H = m + \hat\Delta$", fontsize=SZ + 1, color=INK, ha="center", va="center", fontweight="bold")
    ax.plot([cx - 12, cx + 12], [7.6, 7.6], color=tint(C["out"], 0.35), lw=9, solid_capstyle="round", zorder=5)
    ax.plot([cx - 7.5, cx + 7.5], [7.6, 7.6], color=C["out"], lw=9, solid_capstyle="round", zorder=6)
    ax.scatter([cx], [7.6], s=170, color="white", edgecolor=C["out"], linewidth=2.5, zorder=7)
    ax.text(cx, 4.0, "conformal interval", fontsize=ST, color=C["out"], ha="center", va="center")
    # arrows: all straight, same weight, ending on box edges -----------
    ya = 60.0; arrow((45.5, ya), (48.5, ya), c=C["prior"]); arrow((81.0, ya), (85.0, ya), c=C["sim"]); arrow((81.0, 20.0), (85.0, 20.0), c=C["data"])
    arrow((138.5, 61.2), (RX, 61.2), c=C["tok"]); arrow((138.5, 36.8), (RX, 36.8), c=C["tok"])
    arrow((cx, 51.0), (cx, 47.0), c=C["centre"]); arrow((cx, 26.5), (cx, 22.5), c=C["corr"])
    # training target: dashed route with rounded corners, solid head into the corrector
    xr = 178.6; pth = rounded_path([(64.75, TOP), (64.75, 79.0), (xr, 79.0), (xr, 36.8), (176.9, 36.8)], r=1.3)
    ax.add_patch(PathPatch(pth, fc="none", ec=C["prior"], lw=2.5, ls=(0, (4, 2.6)), zorder=7, capstyle="round"))
    arrow((177.4, 36.8), (RX + RW, 36.8), c=C["prior"], lw=2.5)
    ax.text(118.5, 74.7, r"training target $\Delta = H(q) - m$", fontsize=ST, color=C["prior"], ha="center", va="center", style="italic")
    if out: fig.savefig(out, dpi=240)
    return fig

if __name__ == "__main__":
    for name, f in (("Fig2_benchmark.png", fig2), ("Fig3_regimes.png", fig3), ("Fig4_streams.png", fig4), ("Fig5_components.png", fig5), ("Fig6_applications.png", fig6)):
        fg = f(); fg.savefig(name, dpi=220, bbox_inches="tight", pad_inches=0.08); plt.close(fg); print("saved", name)
    fg = draw_method("Fig1_method.png"); plt.close(fg); print("saved Fig1_method.png")
