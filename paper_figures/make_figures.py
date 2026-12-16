"""Draw Figures 2 and 3 of the manuscript from the result tables of the three corpora.

Usage (from the repository root):  python paper_figures/make_figures.py
Reads jngb/, sparrow/ and cruz/results/tables/ and writes PDF, SVG, PNG and TIFF files to paper_figures/.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

CORPORA = [("jngb", "JNGB"), ("sparrow", "Sparrow"), ("cruz", "Cruz & Castelli")]

# Okabe-Ito palette, matching Figure 1
BLUE, BLUE_FILL = "#0072B2", "#DCEBFA"
GREY, GREY_DARK = "#BDBDBD", "#7F7F7F"
INK, MUTED = "#222222", "#666666"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": "#4D4D4D",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def tables(corpus):
    return ROOT / corpus / "results" / "tables"


def md_rows(text, header_start):
    """Rows of the first markdown table whose header begins with header_start."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| " + header_start):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            return rows
    raise ValueError(f"table starting with {header_start!r} not found")


def mean(cell):
    return float(cell.split("±")[0])


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# ---------- Figure 2: top-5 vs SQL by number of invoices required ----------
def figure2():
    strata = [("n<5", "<5 invoices"), ("n=5", "=5 invoices"), ("n>5", ">5 invoices")]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.0), sharey=True)
    width = 0.36
    for ax, (key, name) in zip(axes, CORPORA):
        rows = md_rows((tables(key) / "table5_topk_vs_sql.md").read_text(), "invoices needed")
        by = {r[0]: r for r in rows}
        for j, (sk, label) in enumerate(strata):
            n, topk, sql = int(by[sk][1]), float(by[sk][2]), float(by[sk][3])
            for dx, val, color, bold in ((-width / 2, sql, BLUE, True), (width / 2, topk, GREY, False)):
                ax.bar(j + dx, max(val, 0.004), width, color=color, edgecolor="none", zorder=2)
                ax.text(j + dx, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold" if bold else "normal", color=INK if bold else MUTED)
            ax.text(j, -0.11, f"n = {n}", ha="center", va="top", fontsize=7, color=MUTED,
                    transform=ax.get_xaxis_transform())
        ax.set_xticks(range(3), [s[1] for s in strata], fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.set_title(name, fontsize=9.5, fontweight="bold", color=INK, pad=6)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Answer-and-evidence accuracy")
    fig.legend(handles=[Patch(color=BLUE, label="S3: SQL over all extracted records"),
                        Patch(color=GREY, label="S2+calc: top-5 retrieval, same executor")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.2)
    save(fig, "Figure2_topk_vs_sql")


# ---------- Figure 3: accuracy drop at 30% corruption by error type ----------
TYPES = [  # key in table6, row label, changes record selection?
    ("amount", "Amount digit error", False),
    ("row_drop", "Dropped line item", False),
    ("date_shift", "Shifted date", True),
    ("date_blank", "Blank date", True),
    ("swap", "Swapped vendor/seller", True),
    ("vendor_blank", "Blank vendor", True),
    ("id_blank", "Blank invoice no.", True),
    ("nif_error", "NIF digit error", True),
    ("mixed", "Mixed errors", False),
]
ALIASES = {"vendor_swap": "swap", "seller_swap": "swap"}


def figure3():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.4), sharey=True)
    xmax = 0.62
    for ax, (key, name) in zip(axes, CORPORA):
        text = (tables(key) / "table6_corruption_sweep.md").read_text()
        natural = float(re.search(r"natural extraction = ([0-9.]+)", text).group(1))
        acc30 = {ALIASES.get(r[0], r[0]): mean(r[4]) for r in md_rows(text, "Error type")}
        for i, (tk, label, selection) in enumerate(TYPES):
            if tk not in acc30:
                ax.text(0.01, i, "n/a", va="center", fontsize=7.5, color=MUTED)
                continue
            drop = natural - acc30[tk]
            ax.barh(i, max(drop, 0.003), height=0.62, color=BLUE if selection else GREY,
                    edgecolor="none", zorder=2)
            ax.text(drop + 0.012, i, f"{drop:.2f}", va="center", fontsize=7.5,
                    color=INK if selection else MUTED, fontweight="bold" if selection else "normal")
        ax.set_title(f"{name}\n", fontsize=9.5, fontweight="bold", color=INK, pad=4)
        ax.text(0.0, 1.02, f"natural accuracy {natural:.3f}", transform=ax.transAxes,
                fontsize=7.5, color=MUTED)
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_xlabel("Accuracy drop", fontsize=8)
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.6, zorder=0)
        ax.invert_yaxis() if ax is axes[0] else None
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(TYPES)), [t[1] for t in TYPES], fontsize=8)
    fig.legend(handles=[Patch(color=BLUE, label="Scope-related errors (date, entity, identifier)"),
                        Patch(color=GREY, label="Amount, dropped row or mixed errors")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 1.05))
    fig.tight_layout(w_pad=1.0)
    save(fig, "Figure3_error_types")


if __name__ == "__main__":
    figure2()
    figure3()
    print("written to", OUT)
