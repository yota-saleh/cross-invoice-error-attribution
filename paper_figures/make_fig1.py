"""Figure 1: pipeline overview drawn as a plain flowchart (text boxes and arrows only)."""
import matplotlib
from pathlib import Path
OUT = Path(__file__).resolve().parent
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
W, H = 16.0, 9.6
fig, ax = plt.subplots(figsize=(W * 0.62, H * 0.62))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

C = {  # Okabe-Ito based, light fills with dark edges
    "doc": ("#E3F0FA", "#0072B2"), "val": ("#E2F4EC", "#009E73"), "store": ("#FDF0D9", "#E69F00"),
    "q": ("#EFE6F4", "#7B4F9E"), "ans": ("#E0F3F8", "#2A8FB0"), "eval": ("#FBE6DA", "#D55E00"),
    "cor": ("#F2F2F2", "#666666"), "band": ("#FAFAFA", "#CCCCCC"),
}

def box(x, y, w, h, title, lines, kind, dashed=False, tsize=9.5, bsize=8.2):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.4, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color="#1A1A1A")
    ax.text(x + w / 2, y + h - 0.78, "\n".join(lines), ha="center", va="top", fontsize=bsize, color="#222222",
            linespacing=1.3)

def band(y, h, label):
    ax.add_patch(FancyBboxPatch((0.1, y), W - 0.2, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=C["band"][0], ec=C["band"][1], lw=0.8))
    ax.text(0.45, y + h / 2, label, ha="center", va="center", fontsize=9, style="italic", color="#555555", rotation=90)

def arrow(p, q, style="-", color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

def poly(points, style="-", color="#333333"):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, ls=style, color=color, lw=1.2)
    arrow(points[-2], points[-1], style, color)

# bands
band(6.85, 2.55, "Per document")
band(3.75, 2.75, "Store")
band(0.15, 3.35, "Per question")

# row 1: per document
y1, h1 = 7.0, 2.25
box(0.95, y1, 2.45, h1, "Document images", ["invoices and receipts", "(rendered pages,", "phone photographs)"], "doc")
box(3.7, y1, 2.75, h1, "1  OCR", ["Tesseract 5.3.4 (synthetic)", "RapidOCR / PP-OCR (photos)", "words, boxes, confidences"], "doc")
box(6.75, y1, 4.15, h1, "2  Field and line-item extraction",
    ["frozen LayoutLMv3-base (768-d)", "+ hand-crafted layout features", "BiLSTM tagging head (2 × 128)",
     "weak labels; 5-fold cross-fitting"], "doc", bsize=8.0)
box(11.2, y1, 4.55, h1, "3  Accounting validation",
    ["qty × price, line sums, subtotal + VAT = total;", "NIF check digit; date and total plausibility",
     "pass / fail / unavailable + diagnosis"], "val", bsize=8.0)
for a, b in [((3.4, 8.1), (3.7, 8.1)), ((6.45, 8.1), (6.75, 8.1)), ((10.9, 8.1), (11.2, 8.1))]:
    arrow(a, b)

# row 2: store
y2, h2 = 3.9, 2.45
box(0.95, y2, 9.1, h2, "4  Structured store and indexes", [""], "store")
for i, (t, l) in enumerate([("SQLite records", "minor units, ISO dates,\nsource IDs"),
                            ("Entity resolution", "fuzzy match ≥ 88;\nNIF grouping"),
                            ("BM25 + bge-small", "reciprocal rank fusion\n(k = 60), top-5 documents")]):
    x = 1.2 + i * 2.95
    ax.add_patch(FancyBboxPatch((x, 4.1), 2.7, 1.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=C["store"][1], lw=1.0))
    ax.text(x + 1.35, 5.38, t, ha="center", va="top", fontsize=8.4, fontweight="bold")
    ax.text(x + 1.35, 4.98, l, ha="center", va="top", fontsize=7.8, linespacing=1.25)
box(11.2, y2 + 0.2, 4.0, 2.05, "Controlled corruption",
    ["amount, date shift / blank,", "vendor swap / blank, row drop,", "NIF error; 5–30%, 3 seeds"], "cor", dashed=True, bsize=8.0)
arrow((11.2, 5.0), (10.05, 5.0), style="--", color="#666666")
ax.text(10.62, 5.12, "injected\nerrors", ha="center", va="bottom", fontsize=7.6, color="#444444")

# row 1 -> row 2
poly([(13.0, 7.0), (13.0, 6.62), (5.5, 6.62), (5.5, 6.35)])
ax.text(9.2, 6.66, "extracted records + check results", ha="center", va="bottom", fontsize=8)
ax.text(1.1, 6.62, "S0 uses gold records", ha="left", va="center", fontsize=7.8, color="#444444", style="italic")

# row 3: per question
y3, h3 = 0.35, 2.95
box(0.95, y3, 1.75, h3, "Question", ["lookup", "filter", "aggregate", "compare"], "q", bsize=8.0)
box(2.95, y3, 2.1, h3, "5  Router and\nslot parser", ["", "logistic regression", "on entity-masked", "bge-small", "embeddings;", "rule-based slots"],
    "q", bsize=7.8)
box(5.3, y3, 2.6, h3, "6  Record selection", [""], "q")
for i, (t, s) in enumerate([("SQL over all records", "S0, S3, S3-conf, S4"), ("Hybrid top-5 retrieval", "S1, S2, S2+calc")]):
    yy = 1.35 - i * 0.95
    ax.add_patch(FancyBboxPatch((5.5, yy), 2.2, 0.82, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=C["q"][1], lw=1.0))
    ax.text(6.6, yy + 0.72, t, ha="center", va="top", fontsize=7.8, fontweight="bold")
    ax.text(6.6, yy + 0.34, s, ha="center", va="top", fontsize=7.6)
box(8.15, y3, 2.3, h3, "7  Answer\ncomputation", [""], "ans")
for i, (t, s) in enumerate([("Executor", "exact integer arithmetic"), ("LLM (S1, S2)", "Qwen2.5-1.5B-Instruct")]):
    yy = 1.35 - i * 0.95
    ax.add_patch(FancyBboxPatch((8.3, yy), 2.0, 0.82, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=C["ans"][1], lw=1.0))
    ax.text(9.3, yy + 0.74, t, ha="center", va="top", fontsize=7.8, fontweight="bold")
    ax.text(9.3, yy + 0.47, s, ha="center", va="top", fontsize=7.2, linespacing=1.2)
box(10.7, y3, 2.15, h3, "Risk and\nabstention", ["", "gradient boosting;", "confidence-only", "(S3-conf) vs", "validation-aware", "(S4)"], "ans",
    bsize=7.8)
box(13.1, y3, 2.65, h3, "8  Evaluation", ["", "answer and exact", "evidence set", "error = wrong values", "+ extra − omitted", "AURC; omission guard"],
    "eval", bsize=7.8)
for a, b in [((2.7, 1.8), (2.95, 1.8)), ((5.05, 1.8), (5.3, 1.8)), ((7.9, 1.8), (8.15, 1.8)),
             ((10.45, 1.8), (10.7, 1.8)), ((12.85, 1.8), (13.1, 1.8))]:
    arrow(a, b)

# store -> record selection (query)
arrow((4.5, 3.9), (6.0, 3.3), style="--", color=C["store"][1])
ax.text(5.15, 3.55, "query", fontsize=7.6, ha="right", color="#444444")
# validation -> risk model
poly([(15.45, 7.0), (15.45, 3.55), (11.8, 3.55), (11.8, 3.3)], style=":", color=C["val"][1])
ax.text(13.6, 3.6, "check features", fontsize=7.6, ha="center", va="bottom", color="#2F6B50")

# legend
lx, ly = 0.3, 0.02
fig.text(0.5, 0.005, "Solid arrows: data flow.   Dashed: queries and injected errors.   Dotted: validation features used by the risk model.",
         ha="center", va="bottom", fontsize=7.8, color="#333333")
plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.04)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"Figure1_pipeline.{ext}", dpi=600 if ext == "png" else None)
print("ok")
