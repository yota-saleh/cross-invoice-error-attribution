"""Figure 1: pipeline overview (colour flowchart: boxes, text, simple line icons, arrows)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Ellipse, Rectangle
from matplotlib.path import Path
from matplotlib.patches import PathPatch

plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})

W, H = 7.2, 4.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

C = {  # header, body
    "doc": ("#2563EB", "#E8F0FE"), "ocr": ("#0284C7", "#E3F4FC"), "ext": ("#7C3AED", "#F0EAFE"),
    "val": ("#059669", "#E3F5EE"), "store": ("#D97706", "#FEF3E0"), "ent": ("#B45309", "#FBEFE2"),
    "idx": ("#4F46E5", "#ECEBFD"), "cor": ("#DC2626", "#FDECEC"), "q": ("#CA8A04", "#FEF7DC"),
    "rt": ("#0D9488", "#E2F4F2"), "sel": ("#0891B2", "#E2F4F8"), "ans": ("#4338CA", "#EAE9FC"),
    "risk": ("#475569", "#EEF1F5"), "ev": ("#C026D3", "#FAE8FC"),
}
LANE = [("Per\ndocument", "#1E40AF", "#F3F7FF", "#BFD3F7"),
        ("Store", "#92400E", "#FFF9F0", "#F3D9B1"),
        ("Per\nquestion", "#115E59", "#F2FAF9", "#B6E0DB")]
INK, BODY, LINE = "#111827", "#1F2937", "#374151"
HDR = 0.25           # header bar height (in)
TS, BS = 6.9, 6.0    # header title / body font
texts = []


# ---------- icons (drawn in white inside the header bar)
def icon(kind, cx, cy, s=0.075, col="white"):
    lw = 0.75
    if kind == "doc":
        ax.add_patch(Rectangle((cx - s * 0.7, cy - s), s * 1.4, s * 2, fill=False, ec=col, lw=lw, zorder=7))
        for k in (-0.4, 0.05, 0.5):
            ax.plot([cx - s * 0.4, cx + s * 0.4], [cy + k * s, cy + k * s], color=col, lw=lw * 0.8, zorder=7)
    elif kind == "lens":
        ax.add_patch(Circle((cx - s * 0.2, cy + s * 0.2), s * 0.62, fill=False, ec=col, lw=lw, zorder=7))
        ax.plot([cx + s * 0.25, cx + s * 0.9], [cy - s * 0.25, cy - s * 0.9], color=col, lw=lw * 1.4, zorder=7)
    elif kind == "tag":
        ax.add_patch(Polygon([(cx - s, cy + s * 0.7), (cx + s * 0.3, cy + s * 0.7), (cx + s, cy),
                              (cx + s * 0.3, cy - s * 0.7), (cx - s, cy - s * 0.7)], closed=True, fill=False,
                             ec=col, lw=lw, zorder=7))
        ax.add_patch(Circle((cx + s * 0.25, cy), s * 0.15, fc=col, ec="none", zorder=7))
    elif kind == "check":
        ax.add_patch(Circle((cx, cy), s * 0.95, fill=False, ec=col, lw=lw, zorder=7))
        ax.plot([cx - s * 0.45, cx - s * 0.1, cx + s * 0.5], [cy, cy - s * 0.4, cy + s * 0.4], color=col,
                lw=lw * 1.2, zorder=7, solid_capstyle="round")
    elif kind == "db":
        for k in (0.65, 0.0, -0.65):
            ax.add_patch(Ellipse((cx, cy + k * s), s * 1.6, s * 0.55, fill=False, ec=col, lw=lw, zorder=7))
        ax.plot([cx - s * 0.8] * 2, [cy - s * 0.65, cy + s * 0.65], color=col, lw=lw, zorder=7)
        ax.plot([cx + s * 0.8] * 2, [cy - s * 0.65, cy + s * 0.65], color=col, lw=lw, zorder=7)
    elif kind == "link":
        pts = [(cx, cy + s * 0.8), (cx - s * 0.8, cy - s * 0.6), (cx + s * 0.8, cy - s * 0.6)]
        ax.add_patch(Polygon(pts, closed=True, fill=False, ec=col, lw=lw, zorder=7))
        for p in pts:
            ax.add_patch(Circle(p, s * 0.25, fc=C_cur[0], ec=col, lw=lw, zorder=8))
    elif kind == "layers":
        for k in (0.5, 0.0, -0.5):
            ax.add_patch(Polygon([(cx - s, cy + k * s), (cx, cy + k * s + s * 0.4), (cx + s, cy + k * s),
                                  (cx, cy + k * s - s * 0.4)], closed=True, fc=C_cur[0], ec=col, lw=lw, zorder=7))
    elif kind == "warn":
        ax.add_patch(Polygon([(cx, cy + s * 0.95), (cx - s, cy - s * 0.8), (cx + s, cy - s * 0.8)], closed=True,
                             fill=False, ec=col, lw=lw, zorder=7, joinstyle="round"))
        ax.plot([cx, cx], [cy - s * 0.1, cy + s * 0.45], color=col, lw=lw * 1.2, zorder=7)
        ax.add_patch(Circle((cx, cy - s * 0.45), s * 0.08, fc=col, ec="none", zorder=7))
    elif kind == "qmark":
        ax.add_patch(Circle((cx, cy), s * 0.95, fill=False, ec=col, lw=lw, zorder=7))
        ax.text(cx, cy - s * 0.05, "?", ha="center", va="center", color=col, fontsize=5.6, fontweight="bold", zorder=7)
    elif kind == "route":
        ax.plot([cx - s, cx - s * 0.1], [cy, cy], color=col, lw=lw, zorder=7)
        ax.plot([cx - s * 0.1, cx + s * 0.8], [cy, cy + s * 0.7], color=col, lw=lw, zorder=7)
        ax.plot([cx - s * 0.1, cx + s * 0.8], [cy, cy - s * 0.7], color=col, lw=lw, zorder=7)
        for yy in (s * 0.7, -s * 0.7):
            ax.add_patch(Circle((cx + s * 0.85, cy + yy), s * 0.18, fc=col, ec="none", zorder=7))
    elif kind == "filter":
        ax.add_patch(Polygon([(cx - s, cy + s * 0.75), (cx + s, cy + s * 0.75), (cx + s * 0.2, cy - s * 0.1),
                              (cx + s * 0.2, cy - s * 0.85), (cx - s * 0.2, cy - s * 0.6), (cx - s * 0.2, cy - s * 0.1)],
                             closed=True, fill=False, ec=col, lw=lw, zorder=7))
    elif kind == "calc":
        ax.add_patch(Rectangle((cx - s * 0.75, cy - s), s * 1.5, s * 2, fill=False, ec=col, lw=lw, zorder=7))
        ax.add_patch(Rectangle((cx - s * 0.5, cy + s * 0.3), s, s * 0.45, fill=False, ec=col, lw=lw * 0.8, zorder=7))
        for i in (-0.35, 0.35):
            for j in (-0.15, -0.6):
                ax.add_patch(Circle((cx + i * s, cy + j * s), s * 0.1, fc=col, ec="none", zorder=7))
    elif kind == "shield":
        ax.add_patch(Polygon([(cx, cy + s), (cx + s * 0.85, cy + s * 0.6), (cx + s * 0.7, cy - s * 0.4),
                              (cx, cy - s), (cx - s * 0.7, cy - s * 0.4), (cx - s * 0.85, cy + s * 0.6)],
                             closed=True, fill=False, ec=col, lw=lw, zorder=7))
    elif kind == "chart":
        for i, hh in enumerate((0.6, 1.1, 1.6)):
            ax.add_patch(Rectangle((cx - s * 0.85 + i * s * 0.62, cy - s * 0.8), s * 0.42, s * hh, fc=col, ec="none", zorder=7))


def card(x, y, w, h, key, title, body, ic=None, dashed=False, num=None, bsize=BS, tsize=TS):
    global C_cur
    C_cur = C[key]
    hc, bc = C[key]
    ls = (0, (3, 1.8)) if dashed else "-"
    # body
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=bc, ec=hc, lw=0.9, ls=ls, zorder=3))
    # header (rounded top, square bottom)
    ax.add_patch(FancyBboxPatch((x, y + h - HDR), w, HDR, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=hc, ec=hc, lw=0.9, ls=ls, zorder=4))
    ax.add_patch(Rectangle((x + 0.0045, y + h - HDR), w - 0.009, HDR / 2, fc=hc, ec="none", zorder=4))
    hy = y + h - HDR / 2
    label = f"{num}  {title}" if num else title
    if ic:
        tw_icon = 0.20
        icon(ic, x + 0.13, hy)
        t = ax.text(x + tw_icon + (w - tw_icon) / 2, hy - 0.005, label, ha="center", va="center",
                    color="white", fontsize=tsize, fontweight="bold", zorder=6)
        texts.append((t, (x + tw_icon, y + h - HDR, w - tw_icon, HDR)))
    else:
        t = ax.text(x + w / 2, hy, label, ha="center", va="center", color="white", fontsize=tsize,
                    fontweight="bold", zorder=6)
        texts.append((t, (x, y + h - HDR, w, HDR)))
    t = ax.text(x + w / 2, y + (h - HDR) / 2, "\n".join(body), ha="center", va="center", color=BODY,
                fontsize=bsize, linespacing=1.3, zorder=6)
    texts.append((t, (x, y, w, h - HDR)))
    return x, y, w, h


def arrow(pts, style="-", color=LINE, lw=0.85):
    ls = {"-": "-", "--": (0, (3.5, 2)), ":": (0, (1, 1.5))}[style]
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_joinstyle="miter")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, lw=lw, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=2))


def alabel(x, y, s, color=LINE, ha="center", italic=False):
    ax.text(x, y, s, ha=ha, va="center", fontsize=5.7, color=color, zorder=6,
            style="italic" if italic else "normal", bbox=dict(fc="white", ec="none", pad=0.7))


# ---------- lanes
X0, XR = 0.80, W - 0.14
lanes = [(2.96, 0.98), (1.73, 0.98), (0.40, 1.10)]
for (name, col, bg, edge), (y, h) in zip(LANE, lanes):
    ax.add_patch(FancyBboxPatch((X0 - 0.06, y), XR - X0 + 0.06, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=bg, ec=edge, lw=0.8, zorder=0))
    tag_h = 0.50
    ty = y + h / 2
    ax.add_patch(Polygon([(0.06, ty + tag_h / 2), (0.60, ty + tag_h / 2), (0.70, ty), (0.60, ty - tag_h / 2),
                          (0.06, ty - tag_h / 2)], closed=True, fc=col, ec="none", zorder=1, joinstyle="round"))
    ax.text(0.34, ty, name, ha="center", va="center", color="white", fontsize=6.8, fontweight="bold",
            linespacing=1.05, zorder=2)

# ---------- lane 1: per document
y1, h1, g = 3.08, 0.74, 0.20
x = X0 + 0.06
w1 = [1.20, 1.30, 1.40]
A = card(x, y1, w1[0], h1, "doc", "Document images", ["invoices and receipts", "pages and photographs"], "doc"); x += w1[0] + g
B = card(x, y1, w1[1], h1, "ocr", "OCR", ["Tesseract 5 (synthetic)", "RapidOCR (photographs)"], "lens", num=1); x += w1[1] + g
Cc = card(x, y1, w1[2], h1, "ext", "Field extraction", ["frozen LayoutLMv3", "+ BiLSTM tagger"], "tag", num=2); x += w1[2] + g
D = card(x, y1, XR - 0.08 - x, h1, "val", "Accounting validation", ["arithmetic and NIF checks", "pass / fail / unavailable"], "check", num=3)
ym = y1 + (h1 - HDR) / 2 + 0.06
for a, b in [(A, B), (B, Cc), (Cc, D)]:
    arrow([(a[0] + a[2], ym), (b[0], ym)])

# ---------- lane 2: store
y2, h2 = 1.85, 0.74
x = X0 + 0.06
I1 = card(x, y2, 1.16, h2, "idx", "Hybrid index", ["BM25 + bge-small", "fused with RRF"], "layers"); x += 1.16 + 0.12
E1 = card(x, y2, 1.26, h2, "ent", "Entity resolution", ["fuzzy match ≥ 88", "NIF grouping"], "link"); x += 1.26 + 0.12
S1 = card(x, y2, 1.46, h2, "store", "Structured store", ["SQLite records, cents,", "ISO dates, invoice IDs"], "db", num=4)
F = card(D[0], y2, D[2], h2, "cor", "Controlled corruption", ["date, vendor, amount, row,", "NIF errors; 5–30%, 3 seeds"],
         "warn", dashed=True)
# bracket over the three store components
bx0, bx1 = I1[0], S1[0] + S1[2]

arrow([(F[0], y2 + (h2 - HDR) / 2), (S1[0] + S1[2], y2 + (h2 - HDR) / 2)], "--", C["cor"][0])
alabel((F[0] + S1[0] + S1[2]) / 2, y2 + (h2 - HDR) / 2 + 0.12, "injected", C["cor"][0])

# validation -> store
xv = D[0] + 0.35
xs_ = S1[0] + S1[2] * 0.55
yc = 2.80
arrow([(xv, y1), (xv, yc), (xs_, yc), (xs_, y2 + h2)])
alabel((xv + xs_) / 2 - 0.05, yc, "extracted records + check results")
ax.text(I1[0] + 0.02, yc, "S0 uses gold records", ha="left", va="center", fontsize=5.7, color="#6B7280",
        style="italic", zorder=6)

# ---------- lane 3: per question
y3, h3, g3 = 0.50, 0.90, 0.13
x = X0 + 0.06
w3 = [0.70, 0.82, 1.06, 0.92, 0.92]
G = card(x, y3, w3[0], h3, "q", "Question", ["lookup, filter", "aggregate", "compare"], "qmark"); x += w3[0] + g3
Hh = card(x, y3, w3[1], h3, "rt", "Router", ["intent classifier", "+ slot parser"], "route", num=5); x += w3[1] + g3
Ss = card(x, y3, w3[2], h3, "sel", "Record selection", ["SQL over all records", "(S0, S3, S3-conf, S4)", "or top-5 retrieval", "(S1, S2, S2+calc)"],
          "filter", num=6, bsize=5.8, tsize=6.4); x += w3[2] + g3
J = card(x, y3, w3[3], h3, "ans", "Answer", ["exact executor", "or LLM (S1, S2):", "Qwen2.5-1.5B"], "calc", num=7); x += w3[3] + g3
K = card(x, y3, w3[4], h3, "risk", "Risk model", ["confidence-only", "vs validation-aware", "→ abstain"], "shield"); x += w3[4] + g3
L = card(x, y3, XR - 0.08 - x, h3, "ev", "Evaluation", ["answer + evidence", "wrong + extra − omitted", "AURC, omission guard"], "chart", num=8)
ym3 = y3 + (h3 - HDR) / 2 + 0.06
for a, b in [(G, Hh), (Hh, Ss), (Ss, J), (J, K), (K, L)]:
    arrow([(a[0] + a[2], ym3), (b[0], ym3)])

# store / index -> record selection
xa = Ss[0] + Ss[2] * 0.30
xb = Ss[0] + Ss[2] * 0.72
ya = 1.60
arrow([(I1[0] + I1[2] * 0.5, y2), (I1[0] + I1[2] * 0.5, ya), (xa, ya), (xa, y3 + h3)], "--", C["idx"][0])
arrow([(S1[0] + S1[2] * 0.4, y2), (S1[0] + S1[2] * 0.4, ya + 0.04), (xb, ya + 0.04), (xb, y3 + h3)], "--", C["store"][0])
alabel(I1[0] + I1[2] * 0.5 + 0.30, ya, "top-5", C["idx"][0])
alabel(S1[0] + S1[2] * 0.4 + 0.33, ya + 0.04, "SQL query", "#B45309")

# check features: validation -> risk model, down the right margin
xr = XR - 0.04
yk = 1.56
arrow([(D[0] + D[2], y1 + 0.20), (xr, y1 + 0.20), (xr, yk), (K[0] + K[2] / 2, yk), (K[0] + K[2] / 2, y3 + h3)],
      ":", C["val"][0], lw=1.0)
alabel((K[0] + K[2] / 2 + xr) / 2, yk, "check features", C["val"][0])

# ---------- legend
ly = 0.18
items = [("-", LINE, "data flow"), ("--", LINE, "queries and injected errors"), (":", C["val"][0], "validation features for the risk model")]
for (st, col, s), x0 in zip(items, [1.35, 2.75, 4.55]):
    ls = {"-": "-", "--": (0, (3.5, 2)), ":": (0, (1, 1.5))}[st]
    ax.plot([x0, x0 + 0.32], [ly, ly], color=col, lw=1.0, ls=ls)
    ax.text(x0 + 0.40, ly, s, va="center", fontsize=6.0, color=BODY)

# ---------- overflow check
fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
bad = []
for t, (bx, by, bw, bh) in texts:
    e = t.get_window_extent(r).transformed(inv)
    m = 0.03
    if e.x0 < bx + m or e.x1 > bx + bw - m or e.y0 < by + 0.015 or e.y1 > by + bh - 0.015:
        bad.append((t.get_text()[:25], round(e.x0 - bx, 3), round(bx + bw - e.x1, 3), round(e.y0 - by, 3), round(by + bh - e.y1, 3)))
print("overflows:", bad)

out = sys.argv[1] if len(sys.argv) > 1 else "Figure1_pipeline_drawn"
fig.savefig(f"{out}.pdf"); fig.savefig(f"{out}.svg")
fig.savefig(f"{out}.png", dpi=600); fig.savefig(f"{out}_preview.png", dpi=220)
