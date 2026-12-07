"""Render the four cross-platform citizen-science stress-test figures in three print styles and audit the exports.

Run with Python, Matplotlib, NumPy, Pillow and PyMuPDF installed. Paths are
relative to this file. The frozen inputs are opened only for reading.
"""

import csv
import json
import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
OUT = ROOT / "figures" / "candidates"
FIG_W = 159.2 / 25.4
FIG_H = 4.4
WIDTH, HEIGHT = 72 * FIG_W, 72 * FIG_H
DPI = 600
Z = 1.96
ALPHA = 0.05

# Keep even Matplotlib's font-cache writes inside the project on direct runs.
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    _session = TemporaryDirectory(prefix=".render-", dir=OUT)
    os.environ["MPLCONFIGDIR"] = _session.name

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
try:
    import pymupdf as fitz
except ImportError:
    import fitz


FILENAMES = (
    "table1a_t1_zhang2026_effort_and_iv", "table1b_t1_zhang2026_safe_operating_space",
    "table2a_t2_estien2024_redlining_decomposition", "table2b_t2_estien2024_clade_and_city_audit",
    "table2c_t2_grade_medians", "table3a_t3_schrimpf2021_all82_species_nb2",
    "table3b_t3_schrimpf2021_ablation_summary", "table3c_t3_checklist_shifts",
    "table4a_t4_mandeville2023_wdpa_concentration", "table4b_t4_mandeville2023_lorenz_and_taxa",
    "table5_unified_3gate_diagnostic_scorecard",
)
MODELS = ("M0_Published_NB2", "M1_ExtEffort_Phenology", "M2_Ablation_NoEffort",
          "M3_Ablation_Sparse25", "M4_Ablation_SpatialShift")
TERMS = ("pandemic:land", "pandemic:air", "pandemic:road")
SPECS = ("Baseline", "Effort-Adjusted")


def load_data():
    with (TABLES / "summary_key_metrics.json").open(encoding="utf-8-sig") as src:
        summary = json.load(src)
    tables = {}
    for stem in FILENAMES:
        with (TABLES / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as src:
            rows = list(csv.DictReader(src))
        if len(rows) != summary["table_rows"][stem]:
            raise ValueError(f"Frozen row count mismatch in {stem}")
        tables[stem.split("_")[0][5:]] = rows
    return tables


def one(rows, **keys):
    hits = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(hits) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(hits)}")
    return hits[0]


def num(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field} in {row}")
    return value


def flag(row, field):
    return {"True": True, "False": False}[row[field]]


def count(row, field):
    value = num(row, field)
    if not value.is_integer():
        raise ValueError(f"Expected integer {field}: {value}")
    return int(value)


def p_label(p):
    return "p < 0.001" if p < .001 else f"p = {p:.3f}"


@dataclass(frozen=True)
class Style:
    variant: str
    robust: str
    base: str
    secondary: str
    highlight: str
    band: str
    font: str


STYLES = (
    Style("A", "#1E3A5F", "#9B2C2C", "#4A5568", "#74869B", "#F1F5F9", "DejaVu Sans"),
    Style("B", "#1B6B63", "#C45A3B", "#3B6E9C", "#D49B2A", "#FEF3C7", "Arial"),
    Style("C", "#2E6B5E", "#B7791F", "#3C5488", "#A63D40", "#F3F4F6", "DejaVu Serif"),
)


def config(s):
    return {
        "font.family": "sans-serif", "font.sans-serif": [s.font, "DejaVu Sans"]
        if s.variant != "C" else ["DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.edgecolor": "#222222", "axes.linewidth": .75,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 3, "ytick.major.pad": 3,
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF", "savefig.transparent": False,
        "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "text.usetex": False, "legend.frameon": False,
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "axes.formatter.useoffset": False, "path.simplify": False,
    }


# Layout in final printed points. A labelled row and its plotting area share
# a panel allocation, so long category names don't steal width from a neighbour.
def label(fig, x, y, text, size=7.5, **kwargs):
    return fig.text(x / WIDTH, y / HEIGHT, text, fontsize=size, va="center", **kwargs)


def axes(fig, left, bottom, right, top):
    return fig.add_axes([left / WIDTH, bottom / HEIGHT,
                         (right-left) / WIDTH, (top-bottom) / HEIGHT])


def page(s, title, headers, split):
    fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
    family = {"fontfamily": "DejaVu Serif"} if s.variant == "C" else {}
    label(fig, 6, 306, title, 10, weight="bold", **family)
    for tag, heading, left, right in zip("ab", headers, (5, split), (split-6, WIDTH-5)):
        if s.variant == "C":
            fig.add_artist(Rectangle((left/WIDTH, 275/HEIGHT), (right-left)/WIDTH,
                                     18/HEIGHT, transform=fig.transFigure,
                                     facecolor="#F3F4F6", edgecolor="none", zorder=0))
        nature = s.variant == "B"
        label(fig, left+2, 284, tag if nature else f"({tag})", 12, weight="bold", **family)
        label(fig, left+(16 if nature else 25), 284, heading, 9.5, **family)
    return fig


def row_axis(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    for tick in ax.get_yticklabels():
        tick.set_linespacing(1.42)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)


def ref(ax, value=0, vertical=True):
    method = ax.axvline if vertical else ax.axhline
    method(value, color="#767E87", lw=.7, ls=(0, (3, 2)), zorder=.8)


def rules(ax, n, s):
    if s.variant == "C":
        for y in np.arange(.5, n-1):
            ax.axhline(y, color="#CBD5E1", lw=.55, ls=":", zorder=.3)


def symbol(s, second):
    return {"A": ("o", "o"), "B": ("o", "D"), "C": ("s", "o")}[s.variant][second]


def key(fig, s, x, y, labels, colors):
    handles = [Line2D([], [], ls="none", marker=symbol(s, i), markersize=4,
                      markeredgecolor=c, markerfacecolor=c if i else "white",
                      label=name) for i, (name, c) in enumerate(zip(labels, colors))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x/WIDTH, y/HEIGHT),
               ncol=len(handles), borderaxespad=0, borderpad=0, handletextpad=.25,
               columnspacing=.9, handlelength=1)


def point(ax, s, x, y, color, second=True, bounds=None):
    if bounds is not None:
        lo, hi = bounds
        if not lo <= x <= hi:
            raise ValueError(f"Estimate {x} outside interval {bounds}")
        if s.variant == "B":
            ax.add_patch(Rectangle((lo, y-.095), hi-lo, .19, facecolor=color,
                                   alpha=.18, edgecolor="none", zorder=1))
        ax.hlines(y, lo, hi, color=color, lw=1, zorder=2)
        if s.variant == "C":
            ax.vlines([lo, hi], y-.09, y+.09, color=color, lw=.8)
    ax.plot(x, y, marker=symbol(s, second), ms=4, mew=.95, linestyle="none",
            mec=color, mfc=color if second else "white", zorder=4)


def connect(ax, s, start, end):
    if s.variant == "B":
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=s.secondary,
                    lw=.8, mutation_scale=7, shrinkA=2.5, shrinkB=2.5), zorder=2)
    else:
        ax.plot([start[0], end[0]], [start[1], end[1]], color="#AAB2BC",
                lw=.75, ls=":" if s.variant == "C" else "-", zorder=1)


def beta_interval(r):
    x, se = num(r, "beta"), num(r, "se")
    return x, (x-Z*se, x+Z*se)


def figure1(t, s):
    fig = page(s, "T1 · Science 2026   Solar policy and survey effort",
               ("Specification stress test", "Observer-count regimes"), 244)
    ax, bx = axes(fig, 98, 82, 234, 248), axes(fig, 315, 82, 442, 248)
    colors = (s.base, s.robust)
    key(fig, s, 7, 262, ("Baseline duration", "Adjusted: ln BT + ln BN"), colors)
    label(fig, 247, 262, "PI slope on Shannon diversity · 95% CI")
    rows = [
        ("PI → ln(BT)", "direct_effort", "ln_BT", "PI"),
        ("PI → ln(BN)", "direct_effort", "ln_BN", "PI"),
        ("ln(richness)", "main", "ln_Richness", "PI"),
        ("2SLS · Sun_ccpu", "IV_Sun_ccpu", "ShannonBD", "PI"),
        ("Shannon · main", "main", "ShannonBD", "PI"),
        ("+ Nightlight", "nighttime_light", "ShannonBD", "PI"),
        ("2020–2023", "2020-2023", "ShannonBD", "PI"),
        ("PV · ICtotal", "capacity_as_exposure", "ShannonBD", "ICtotal"),
        ("Observed PI only", "observed_PI_only", "ShannonBD", "PI"),
        ("Lead placebo (t+1)", "calendar_lead", "ShannonBD", "PI_lead1"),
    ]
    row_axis(ax, [r[0] for r in rows])
    ax.axvspan(-Z, Z, facecolor=s.band, zorder=0)
    ref(ax)
    rules(ax, len(rows), s)
    for y, (_, analysis, outcome, exposure) in enumerate(rows):
        selector = dict(analysis=analysis, outcome=outcome, exposure=exposure)
        if analysis == "direct_effort":
            x = num(one(t["1a"], **selector, specification="No effort controls"), "t")
            ax.plot(x, y, "x", color=s.secondary, ms=5, mew=1.2)
            continue
        a, b = [num(one(t["1a"], **selector, specification=spec), "t") for spec in SPECS]
        connect(ax, s, (a, y), (b, y))
        point(ax, s, a, y, s.base, False)
        point(ax, s, b, y, s.robust)
    ax.set_xlim(min(ax.get_xlim()[0], -8), max(ax.get_xlim()[1], 2.4))
    ax.set_xticks([-8, -4, 0, 2])
    ax.set_xlabel("PI test statistic, t")

    full = [one(t["1a"], analysis="main", outcome="ShannonBD", exposure="PI",
                specification=spec) for spec in SPECS]
    regimes = ("BN==1", "BN2-3", "BN4-5", "BN6-9", "BN>=10", "BN>=20")
    groups = [full] + [[one(t["1b"], analysis=r, specification=spec) for spec in SPECS]
                       for r in regimes]
    full_n = count(full[0], "N")
    names = ["Full panel", "BN = 1", "BN 2–3", "BN 4–5", "BN 6–9", "BN ≥ 10", "BN ≥ 20"]
    for i in (1, 2):
        names[i] += f"\n{count(groups[i][0], 'N')/full_n:.1%}"
    row_axis(bx, names)
    bx.axhspan(4.5, 6.5, facecolor=s.band, zorder=0)
    rules(bx, len(groups), s)
    ref(bx)
    for y, pair in enumerate(groups):
        for j, r in enumerate(pair):
            x, ci = beta_interval(r)
            point(bx, s, x, y+(j-.5)*.34, colors[j], bool(j), ci)
    bx.set_xticks([-.04, -.02, 0, .02], ["−.04", "−.02", "0", ".02"])
    bx.set_xlabel("PI coefficient, β")
    iv = [one(t["1a"], analysis="IV_Sun_ccpu", specification=k) for k in SPECS]
    label(fig, 7, 43, f"× Direct effort model   |   Null band: |t| ≤ {Z:g}")
    label(fig, 7, 29, "IV first-stage F: " + " / ".join(f"{num(r, 'first_stage_F'):.1f}" for r in iv))
    label(fig, 247, 43, f"Regime fit N as % of full N = {full_n:,}")
    label(fig, 247, 29, "BN ≥ 10: p = " + " / ".join(f"{num(r, 'p'):.3f}" for r in groups[5]))
    cv = one(t["1b"], analysis="LOPO_summary")
    label(fig, 7, 11, f"LOPO {count(cv, 'wins')}/{count(cv, 'provinces')} provinces: "
          f"RMSE gain {num(cv, 'gain'):+.3f} [{num(cv, 'ci_low'):.3f}, {num(cv, 'ci_high'):.3f}]")
    return fig


def richness_interval(row, original):
    """Transform one Wald interval, centering it on the matching CSV estimand.

    With log1p density, (1+D)/(1+A) = exp(beta). For the original-density
    contrast, condition on the fitted A mean in the frozen table. Its joint
    covariance with beta is unavailable. The clade audit uses pct_D_vs_A,
    the contrast on 1+density, as specified in table 2b.
    """
    b, se = num(row, "beta_D"), num(row, "se_D")
    scale = row["response_scale"]
    if scale not in ("log", "log1p") or row["status"] != "ok":
        raise ValueError(f"Invalid richness fit: {row}")
    factor = 100.
    if original and scale == "log1p":
        factor *= 1 + 1/num(row, "adjusted_A")
    field = "pct_D_vs_A_original_scale" if original else "pct_D_vs_A"
    x = num(row, field)
    if not math.isclose(factor*math.expm1(b), x, abs_tol=1e-8):
        raise ValueError(f"Back-transformation does not reproduce {field}")
    return x, (factor*math.expm1(b-Z*se), factor*math.expm1(b+Z*se))


def forest_pairs(ax, s, row_pairs, labels, colors, original, show_arrow=True):
    row_axis(ax, labels)
    ref(ax)
    rules(ax, len(labels), s)
    for y, pair in enumerate(row_pairs):
        estimates = [richness_interval(r, original) for r in pair]
        positions = [y-.16, y+.16]
        if s.variant == "B" and show_arrow:
            connect(ax, s, (estimates[0][0], positions[0]), (estimates[1][0], positions[1]))
        for j, (x, ci) in enumerate(estimates):
            point(ax, s, x, positions[j], colors[j], bool(j), ci)
    ax.margins(x=.06)
    ax.set_xticks([-40, -20, 0, 20])


def figure2(t, s):
    fig = page(s, "T2 · PNAS 2024   Redlining, richness and native share",
               ("Grade D versus A", "Clades and composition"), 232)
    ax = axes(fig, 83, 83, 222, 248)
    # A 6:2 split keeps the two scales, ticks and units independent.
    grid = fig.add_gridspec(2, 1, left=310/WIDTH, right=442/WIDTH,
                           bottom=54/HEIGHT, top=250/HEIGHT,
                           height_ratios=[6, 2], hspace=.74)
    bx, cx = (fig.add_subplot(grid[i]) for i in range(2))
    a_colors, b_colors = (s.secondary, s.robust), (s.base, s.robust)
    key(fig, s, 7, 262, ("All species", "Native species"), a_colors)
    key(fig, s, 234, 262, ("Raw density", "Area + effort"), b_colors)
    specs = ["spp_density", "area", "area_effort", "rare50", "rare100", "area_effort_habitat"]
    pairs = [[one(t["2a"], specification=k, outcome=g) for g in ("All", "Native")] for k in specs]
    labels = ["Raw spp/km²", "+ Area", f"+ Area + effort\nR² = {num(pairs[2][0], 'R2'):.2f}",
              "Rarefied k=50", "Rarefied k=100", "+ Effort + habitat"]
    forest_pairs(ax, s, pairs, labels, a_colors, True, show_arrow=False)
    ax.set_xlabel("Richness contrast (%)")
    groups = ("Mammalia", "Reptilia", "Native_Vertebrates", "Aves", "Amphibia", "Insecta")
    pairs = [[one(t["2b"], axis="clade", group=g, specification=k)
              for k in ("spp_density", "area_effort")] for g in groups]
    forest_pairs(bx, s, pairs, [g.replace("Native_Vertebrates", "Native verts.") for g in groups],
                 b_colors, False)
    bx.set_xlabel("Model contrast (%)", labelpad=2)
    share = [one(t["2a"], outcome="Native_share", specification=k)
             for k in ("rare100", "rare100_habitat")]
    row_axis(cx, ["k=100", "+ NDVI / IMP"])
    ref(cx)
    for y, r in enumerate(share):
        x, half = num(r, "percentage_point_D_vs_A"), 100*Z*num(r, "se_D")
        point(cx, s, x, y, b_colors[y], bool(y), (x-half, x+half))
    cx.set_xticks([-10, -5, 0, 5])
    cx.set_xlabel("Native share (pp)", labelpad=2)
    divider_y = (cx.get_position().y1 + 5/HEIGHT)
    fig.add_artist(Line2D([233/WIDTH, 444/WIDTH], [divider_y]*2, transform=fig.transFigure,
                          color="#CBD5E1", lw=.55))
    insect = pairs[-1][1]
    label(fig, 7, 43, "Raw density CI uses the fitted grade A mean.")
    label(fig, 7, 29, "Clade raw contrasts use 1 + density.")
    label(fig, 7, 14, f"Insecta, adjusted: {num(insect, 'pct_D_vs_A'):+.1f}%, {p_label(num(insect, 'p_D'))}")
    for y, prefix, r in zip((16, 5.8), ("k=100", "+ habitat"), share):
        label(fig, 235, y, f"{prefix}: {num(r, 'percentage_point_D_vs_A'):+.2f} pp, {p_label(num(r, 'p_D'))}")
    return fig


def aligned_interactions(t):
    fits = {}
    for model in MODELS:
        subset = [r for r in t["3a"] if r["model"] == model and r["term"] in TERMS]
        indexed = {(r["sp"], r["term"]): r for r in subset}
        expected = {(r["sp"], term) for r in subset for term in TERMS}
        if (len(indexed) != len(subset) or set(indexed) != expected
                or any(r["status"] != "ok" for r in subset)):
            raise ValueError(f"Incomplete or duplicated focal interactions for {model}")
        fits[model] = indexed
    keys = sorted(fits[MODELS[0]])
    if any(set(m) != set(keys) for m in fits.values()):
        raise ValueError("Species × interaction keys differ between models")
    return [[fits[m][key] for key in keys] for m in MODELS]


def stability(t):
    models = aligned_interactions(t)
    base = models[0]
    m0_sig = np.array([num(r, "p") < ALPHA for r in base])
    pub_sig = np.array([flag(r, "published_sig") for r in base])
    retained, new, correlations = [], [], []
    x = np.array([num(r, "beta") for r in base])
    y = np.array([num(r, "beta") for r in models[1]])
    for model, rows in zip(MODELS, models):
        audit = one(t["3b"], model=model, subset="all")
        significant = np.array([num(r, "p") < ALPHA for r in rows])
        same_sign = np.sign(x) == np.sign([num(r, "beta") for r in rows])
        keep = int(np.count_nonzero(significant & m0_sig & same_sign))
        if (keep != count(audit, "m0_significant_surviving")
                or len(rows) != count(audit, "estimated")
                or np.any(significant & m0_sig & ~same_sign)):
            raise ValueError(f"Detection partition disagrees with the summary for {model}")
        retained.append(keep)
        new.append(int(np.count_nonzero(significant & ~m0_sig)))
        correlations.append(num(audit, "r_published"))
    return (x, y, m0_sig, pub_sig, retained, new, correlations,
            len({r["sp"] for r in base}))


def figure3(t, s):
    x, y, sig, published, retained, new, corr, species = stability(t)
    fig = page(s, "T3 · Science Advances 2021   Bird responses under survey ablations",
               (f"Stability across {species} species", "Five-model stress test"), 224)
    label(fig, 7, 265, f"Pandemic × land, air or road · {len(x)} interactions")
    ax = axes(fig, 41, 90, 207, 256)
    limit = math.ceil(1.06*max(abs(x).max(), abs(y).max())*20)/20
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel="M0 replication coefficient, β", ylabel="M1 effort + phenology, β")
    ax.set_xticks([-.2, 0, .2])
    ax.set_yticks([-.2, 0, .2])
    ref(ax)
    ref(ax, vertical=False)
    ax.plot([-limit, limit], [-limit, limit], color=s.secondary, ls="--", lw=.8, zorder=1)
    masks = (~sig & ~published, ~sig & published, sig)
    groups = ("Null", "Published only", "M0 significant")
    for mask, name, color, marker, size in zip(masks, groups, ("#A9B1BA", s.secondary, s.robust),
             ("o", "s" if s.variant == "C" else "o", symbol(s, True)), (8, 13, 20)):
        ax.scatter(x[mask], y[mask], s=size, marker=marker, linewidths=.55,
                   facecolors="white" if name == "Null" else color, edgecolors=color,
                   label=f"{name} ({int(mask.sum())})", zorder=3)
    pub = one(t["3b"], model=MODELS[1], subset="published_significant")
    within = np.corrcoef(x[sig], y[sig])[0, 1]
    note = (f"M0 vs published: r = {corr[0]:.4f}\n"
            f"M0-sig: r = {within:.3f} ({retained[1]}/{sig.sum()})\n"
            f"Published-sig sign: {count(pub, 'same_sign_published')}/{count(pub, 'estimated')}")
    ax.text(.025, .98, note, transform=ax.transAxes, va="top", fontsize=7.5, linespacing=1.35,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.8, alpha=0.95), zorder=10)
    ax.legend(loc="upper left", bbox_to_anchor=(-.16, -.19), borderpad=0,
              labelspacing=.45, handlelength=1, handletextpad=.4)
    bx, cx = axes(fig, 305, 168, 408, 249), axes(fig, 305, 47, 408, 128)
    names = ["M0 · replication", "M1 · extended", "M2 · no effort", "M3 · sparse ≤25", "M4 · rural drop"]
    row_axis(bx, names)
    row_axis(cx, names)
    label(fig, 230, 262, f"Published β correlation · {len(x)} interactions", 9.5)
    ref(bx, .9)
    bx.set_xlim(0, 1.02)
    bx.set_xticks([0, .5, .9], ["0", ".5", ".90"])
    for i, r in enumerate(corr):
        color = s.robust if i in (0, 1) else (s.base if i == 3 else s.secondary)
        if s.variant == "C":
            bx.barh(i, r, height=.32, color=color, zorder=1)
        else:
            bx.hlines(i, 0, r, color=color, lw=1.6 if s.variant == "B" else .8)
            point(bx, s, r, i, color)
        bx.text(1.04, i, f"{r:.3f}", transform=bx.get_yaxis_transform(), va="center", fontsize=7.5)
    label(fig, 230, 143, "CR1 detections (p < 0.05)", 9.5)
    for i, (keep, added) in enumerate(zip(retained, new)):
        cx.barh(i, keep, height=.45, color=s.robust)
        cx.barh(i, added, left=keep, height=.45, color=s.base)
        cx.text(1.04, i, f"{keep} + {added}", transform=cx.get_yaxis_transform(), va="center", fontsize=7.5)
    cx.set_xlim(0, max(a+b for a, b in zip(retained, new))*1.04)
    cx.set_xticks([0, 10, 20, 30])
    label(fig, 230, 23, "Retained from M0", color=s.robust)
    label(fig, 316, 23, "+ Newly significant", color=s.base)
    shift = one(t["3c"], model=MODELS[4], variable="land")
    label(fig, 230, 9, f"M4 land SMD = {num(shift, 'standardized_difference'):+.2f}")
    return fig


def detection_inset(ax, t, s):
    inset = ax.inset_axes([.08, .44, .56, .46], zorder=6)
    inset.set(xlim=(0, 119), ylim=(0, 9), xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set_visible(False)
    inset.text(1, 8.5, "Species detected (%)", fontsize=7.5, va="center")
    for y, axis, group, name in [(7.05, "threat", "Threatened", "CR/EN/VU"), (3.45, "red", "CR", "CR")]:
        row = one(t["4b"], axis=axis, group=group)
        n = count(row, "species_union")
        inset.text(1, y, f"{name} · {n:,}", fontsize=7.5, va="center")
        for j, (field, color) in enumerate([("noncs_species", s.secondary), ("cs_species", s.robust)]):
            pct = 100*count(row, field)/n
            yy = y - 1.15*(j+1)
            inset.barh(yy, pct, height=.48, color=color)
            inset.text(pct+3, yy, f"{pct:.1f}", fontsize=7.5, va="center", color=color)


def gate_matrix(fig, t):
    studies = ("T1", "T2", "T3", "T3-M2", "T3-M3", "T3-M4", "T4")
    ax = axes(fig, 193, 58, 447, 272)
    ax.set(xlim=(0, 254), ylim=(0, 214))
    ax.axis("off")
    edges = [29, 74, 126, 181, 254]
    for i, name in enumerate(("Gate 1\nEffort", "Gate 2\nBalance", "Gate 3\nDensity", "Empirical\nverdict")):
        ax.text((edges[i]+edges[i+1])/2, 201, name, ha="center", va="center",
                fontsize=8, linespacing=1.35)
    _, _, m0_sig, _, kept, _, _, _ = stability(t)
    m1_r = num(one(t["3b"], model=MODELS[1], subset="M0_significant"), "r_published")
    # The gate-2 contrast uses median observation density in grade D versus A.
    grade_ratio = num(one(t["2c"], holc_grade="D"), "obs_km2") / num(one(t["2c"], holc_grade="A"), "obs_km2")
    for i, study in enumerate(studies):
        row = one(t["5"], study=study)
        g1, g2, g3 = [num(row, f"gate{k}_value") for k in (1, 2, 3)]
        passed = [flag(row, f"gate{k}_pass") for k in (1, 2, 3)]
        if study == "T1":
            metrics = ("BT/BN" if g1 == 0 else "BT + BN", f"{g2:.1%} imp.", f"{g3:.1%} ≤3")
            verdict = ("COLLAPSE", f"p={num(row, 'comparison_p'):.3f}")
        elif study == "T2":
            if not math.isclose(abs(math.log(grade_ratio)), g2, abs_tol=1e-10):
                raise ValueError("Grade medians disagree with the T2 balance gate")
            metrics = ("No effort" if g1 == 0 else "Effort", f"|ln R|={g2:.2f}", f"{g3:.1%} k100")
            verdict = ("RARE NULL" if num(row, "comparison_p") >= ALPHA else "DETECTED",
                       f"p={num(row, 'comparison_p'):.3f}")
        elif study == "T4":
            metrics = ("No effort" if g1 == 0 else "Effort", f"{g2:.1%} top", f"{g3:.1%} >10")
            verdict = ("CS-ONLY LOSS", f"{100*num(row, 'difference'):+.1f} pp")
        else:
            metrics = ("dist+dur" if g1 == 1 else "No effort", f"SMD {g2:.2f}", f"{g3:g}/cty")
            outcomes = {"T3": "SURVIVES", "T3-M2": "INFLATED", "T3-M3": "COLLAPSE", "T3-M4": "ERODED"}
            endpoint = f"{count(row, 'comparison_survived')}/{count(row, 'denominator')}"
            if study == "T3":
                endpoint = f"{kept[1]/m0_sig.sum():.1%} (r={m1_r:.2f})"
            verdict = (outcomes[study], endpoint)
        y = 162-26*i
        ax.text(0, y+12, study, va="center", fontsize=7.5)
        for j in range(4):
            left, right = edges[j:j+2]
            if j == 3:
                fill, (status, value) = "#F3F4F6", verdict
            else:
                status, value = ("PASS" if passed[j] else "FAIL"), metrics[j]
                fill = "#DEEEE8" if passed[j] else "#F8E3E0"
            ax.add_patch(Rectangle((left+.6, y), right-left-1.2, 24,
                                   facecolor=fill, edgecolor="none"))
            ax.text((left+right)/2, y+12, f"{status}\n{value}", ha="center", va="center",
                    fontsize=7.5, linespacing=1.42)


def figure4(t, s):
    fig = page(s, "T4 · CEE 2023   Protected-area records and the three diagnostic gates",
               ("Global concentration", "Seven study designs"), 193)
    ax = axes(fig, 35, 90, 182, 247)
    lorenz = sorted((r for r in t["4b"] if r["axis"] == "lorenz"), key=lambda r: num(r, "pa_fraction"))
    x = np.array([0.] + [100*num(r, "pa_fraction") for r in lorenz])
    if len(lorenz) != 20 or not np.all(np.diff(x) > 0) or x[-1] != 100:
        raise ValueError("Expected the frozen 20-point Lorenz grid ending at 100%")
    g = one(t["4a"], axis="global", group="Global")
    asia = one(t["4a"], axis="continent", group="Asia")
    west = sum(num(one(t["4a"], axis="continent", group=c), "global_cs_share")
               for c in ("Europe", "Americas"))
    ax.axvspan(95, 100, color=s.band, lw=0)
    if s.variant == "C":
        ref(ax, 95)
    ax.plot([0, 100], [0, 100], color="#A2AAB2", lw=.75, ls="--")
    for field, name, color, ls in [("noncs", "Non-CS", s.secondary, "--"),
                                    ("cs", "CS", s.robust, "-")]:
        yy = [0.] + [100*num(r, field+"_cumulative_share") for r in lorenz]
        ax.plot(x, yy, color=color, lw=1.35, ls=ls,
                marker={"A": None, "B": "o", "C": "s"}[s.variant], ms=2.1,
                mfc="white" if field == "noncs" else color,
                label=f"{name} {num(g, field+'_gini'):.3f}", zorder=3)
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 50, 100], yticks=[0, 50, 100],
           xlabel="Protected areas (%)", ylabel="Cumulative records (%)")
    if s.variant == "B":
        label(fig, 8, 262, f"Non-CS {num(g, 'noncs_gini'):.3f}", color=s.secondary)
        label(fig, 90, 262, f"CS {num(g, 'cs_gini'):.3f}", color=s.robust)
    else:
        ax.legend(loc="center left", bbox_to_anchor=(-.17, 1.095), ncol=2, handlelength=1.15,
                  handletextpad=.35, columnspacing=.75, borderpad=0)
    detection_inset(ax, t, s)
    bottom = max(num(r, "pa_fraction") for r in lorenz if num(r, "cs_cumulative_share") == 0)
    label(fig, 6, 48, f"Gini above · {count(g, 'N'):,} protected areas")
    label(fig, 6, 35, f"Top 5%: {num(g, 'cs_top05'):.1%} of CS records")
    label(fig, 6, 22, f"Bottom {bottom:.0%}: zero CS records")
    label(fig, 6, 9, f"Europe + Americas {west:.1%} · Asia {num(asia, 'global_cs_share'):.2%}")
    gate_matrix(fig, t)
    label(fig, 194, 48, "T1 density: BN ≤ 3. T2 density: eligible at k=100.")
    label(fig, 194, 35, "T3: M0 retention, r vs published within M0-significant.")
    label(fig, 194, 22, "M2–M4: sign and significance among published detections.")
    label(fig, 194, 9, f">10 CS records/km²: global {num(g, 'cs_gt10_km2'):.1%}, Asia {num(asia, 'cs_gt10_km2'):.1%}")
    return fig


def pdf_qa(path):
    with fitz.open(path) as doc:
        page_count = len(doc)
        page = doc[0]
        w, h = page.rect.width, page.rect.height
        images = len(page.get_images(full=True))
        image_info = len(page.get_image_info())
        # Default page-clipped extraction could silently discard the very
        # glyphs this check is designed to find. Preserve individual spans.
        flags = ((fitz.TEXTFLAGS_DICT | fitz.TEXT_PRESERVE_SPANS)
                 & ~fitz.TEXT_PRESERVE_IMAGES & ~getattr(fitz, "TEXT_MEDIABOX_CLIP", 0))
        blocks = page.get_text("dict", flags=flags, clip=fitz.INFINITE_RECT())["blocks"]
        spans = [{"id": (bi, li, si), "text": span["text"], "bbox": list(span["bbox"])}
                 for bi, block in enumerate(blocks) for li, line in enumerate(block.get("lines", []))
                 for si, span in enumerate(line["spans"]) if span["text"].strip()]
    clipped, overlaps = [], []
    for span in spans:
        x0, y0, x1, y1 = span["bbox"]
        overflow = max(-x0, -y0, x1-w, y1-h, 0)
        if overflow > 1:
            clipped.append(dict(span, overflow_pt=overflow))
    for a, b in combinations(spans, 2):
        ax0, ay0, ax1, ay1 = a["bbox"]
        bx0, by0, bx1, by1 = b["bbox"]
        area = max(0, min(ax1, bx1)-max(ax0, bx0)) * max(0, min(ay1, by1)-max(ay0, by0))
        if area > 1.0:
            overlaps.append({"first": a, "second": b, "area_pt2": area})
    passed = (page_count == 1 and abs(w-451.2756) <= .1 and abs(h-HEIGHT) <= .1
              and images == image_info == 0 and bool(spans) and not clipped and not overlaps)
    return dict(passed=passed, pages=page_count, width_pt=w, height_pt=h,
                embedded_images=images, displayed_images=image_info, text_spans=len(spans),
                clipped=clipped, overlaps=overlaps)


def png_qa(path):
    with Image.open(path) as im:
        im.load()
        mode, size, dpi = im.mode, im.size, im.info.get("dpi", ())
        white_corner = im.getpixel((0, 0)) == (255, 255, 255)
    passed = (mode == "RGB" and white_corner and len(dpi) == 2 and all(abs(v-DPI) < .02 for v in dpi)
              and all(abs(n-inch*DPI) < 1 for n, inch in zip(size, (FIG_W, FIG_H))))
    return dict(passed=passed, mode=mode, pixels=size, dpi=dpi, white_corner=white_corner)


def export(fig, stem, stage):
    pdf, png = (stage / (stem+ext) for ext in (".pdf", ".png"))
    fig.savefig(pdf, facecolor="#FFFFFF", metadata={"Creator": "cross-platform citizen-science stress-test",
                "CreationDate": None, "ModDate": None})
    # Agg exports opaque RGBA. Write the companion as true 3-channel RGB,
    # preserving the canvas and the physical-resolution metadata.
    rgba = stage / "canvas.png"
    fig.savefig(rgba, dpi=DPI, facecolor="#FFFFFF")
    with Image.open(rgba) as im:
        with im.convert("RGB") as rgb:
            rgb.save(png, dpi=(DPI, DPI))
    pdf_result, png_result = pdf_qa(pdf), png_qa(png)
    pdf.replace(OUT / pdf.name)
    png.replace(OUT / png.name)
    return dict(passed=pdf_result["passed"] and png_result["passed"], pdf=pdf_result, png=png_result)


def main(stage):
    tables = load_data()
    results = {}
    print(f"{'Candidate':<17} {'Width/pt':>9} {'Emb/Drawn':>10} {'Clips':>6} {'Overlaps':>9}  PNG  Result")
    for index, build in enumerate((figure1, figure2, figure3, figure4), 1):
        for style in STYLES:
            stem = f"Fig{index}_variant_{style.variant}"
            try:
                with mpl.rc_context():
                    mpl.rcdefaults()
                    mpl.rcParams.update(config(style))
                    fig = build(tables, style)
                    result = export(fig, stem, stage)
                p = result["pdf"]
                nimages = f"{p['embedded_images']}/{p['displayed_images']}"
                status = "PASS" if result["passed"] else "FAIL"
                png_status = "OK" if result["png"]["passed"] else "FAIL"
                print(f"{stem:<17} {p['width_pt']:9.3f} {nimages:>10} {len(p['clipped']):6} "
                      f"{len(p['overlaps']):9}  {png_status:4} {status}")
            except Exception as exc:
                result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"{stem:<17} FAIL  {result['error']}")
            finally:
                plt.close("all")
            results[stem] = result
    passed = all(r["passed"] for r in results.values())
    report = dict(passed=passed, width_target_pt=WIDTH, width_tolerance_pt=.1,
                  max_canvas_overflow_pt=1, max_overlap_pt2=1, png_target_dpi=DPI,
                  candidates=results)
    path = stage / "technical_qa_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    path.replace(OUT / path.name)
    print(f"{sum(r['passed'] for r in results.values())}/{len(results)} passed. Report: {OUT / path.name}")
    return 0 if passed else 1


if __name__ == "__main__":
    with _session:
        raise SystemExit(main(Path(_session.name)))
