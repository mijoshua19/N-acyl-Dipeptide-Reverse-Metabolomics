"""Render the 195A evidence census with a 400-structure reference in Panel B."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# Preserve SVG labels as live text and embed TrueType fonts in PDF.
matplotlib.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as Curve

CLASSES = ("Experimental only", "Shared", "Predicted only")
SHARED = ("C4:0", "C8:0", "C16:0", "C20:0")
LIMIT = 20 * 20
PALETTES = {"Legacy": ("#DB9A27", "#477B63", "#163960"),
            "InSilico": ("#B62692", "#6A4BA3", "#147D88")}


def load(path):
    counts, totals, classes = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tail, cls = row["AcylChain"], row["EvidenceClass"]
            n, total, ct = (int(row[k]) for k in
                            ("SupportedStructures", "AcylChainTotal", "EvidenceClassTotal"))
            if (tail, cls) in counts or cls not in CLASSES or n < 0:
                raise ValueError(f"Invalid or duplicate entry: {tail}, {cls}")
            if totals.setdefault(tail, total) != total or classes.setdefault(cls, ct) != ct:
                raise ValueError("Inconsistent repeated totals")
            counts[tail, cls] = n
    tails = sorted(totals, key=lambda t: tuple(map(int, t[1:].split(":"))))
    if len(tails) != 20 or not set(SHARED) <= set(tails) or len(counts) != 60:
        raise ValueError("Expected 20 tails × 3 classes, including all four shared tails")
    for t in tails:
        if sum(counts[t, c] for c in CLASSES) != totals[t] or not 0 <= totals[t] <= LIMIT:
            raise ValueError(f"{t}: counts do not reconcile within the design ceiling")
    for c in CLASSES:
        if sum(counts[t, c] for t in tails) != classes[c]:
            raise ValueError(f"{c}: class total mismatch")
    return counts, totals, classes, tails


def ribbon(ax, x, y, X, Y, h, H, color, alpha=1):
    d = (X - x) * .47
    p = [(x,y), (x+d,y), (X-d,Y), (X,Y), (X,Y-H),
         (X-d,Y-H), (x+d,y-h), (x,y-h), (x,y)]
    ax.add_patch(PathPatch(Curve(p, [1,4,4,4,2,4,4,4,79]),
                           facecolor=color, edgecolor="none", alpha=alpha))


def render(data, palette, out):
    counts, totals, classes, tails = data
    colors = dict(zip(CLASSES, palette))
    gray = "#E2E5EA"
    fig = plt.figure(figsize=(12, 6.1), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    txt = ax.text
    txt(.035,.94,"A   Spectral support across 20 acyl tails",size=15,weight="bold")
    txt(.51,.94,"B   Search support across four shared acyl tails",size=15,weight="bold")
    txt(.51,.897,"400 theoretical structures per tail (20 × 20 ordered residue pairs)",size=10)
    txt(.139,.85,"Evidence class",size=10,weight="bold")
    txt(.375,.85,"Acyl tail",size=10,weight="bold")
    left, right, node = .14, .374, .009
    scale = (.70 - 19*.006) / sum(totals.values())
    ty, sy, centers = .82, .82, {}
    order = CLASSES[::-1]
    targets = {}
    for t in tails:
        h = totals[t]*scale
        centers[t] = ty-h/2
        ax.add_patch(Rectangle((right,ty-h),node,h,color="#263C53" if t in SHARED else "#AAB4BF",lw=0))
        txt(.389,centers[t],f"{t}   {totals[t]:,}",va="center",size=9,
            weight="bold" if t in SHARED else "normal")
        for c in order:
            targets[t,c] = ty
            ty -= counts[t,c]*scale
        ty -= .006
    for c in order:
        h = classes[c]*scale
        ax.add_patch(Rectangle((left,sy-h),node,h,color=colors[c],lw=0))
        txt(left-.012,sy-h/2,f"{c}\n{classes[c]:,}",ha="right",va="center",size=9)
        cursor = sy
        for t in tails:
            w = counts[t,c]*scale
            if w:
                ribbon(ax,left+node,cursor,right,targets[t,c],w,w,
                       "#7F8995" if t in SHARED else "#B8C0C9",.50)
                cursor -= w
        sy -= h+.035
    x0, x1 = .574, .964
    def x(n):
        return x0+(x1-x0)*n/LIMIT
    for tick in range(0,LIMIT+1,100):
        ax.plot([x(tick)]*2,[.27,.82],color="#D8DDE4",lw=.7,zorder=0)
        txt(x(tick),.25,str(tick),ha="center",va="top",size=9)
    txt((x0+x1)/2,.205,"Candidate structures (count)",ha="center",size=10)
    for i,t in enumerate(SHARED):
        y = .765-i*.14
        ribbon(ax,.459,centers[t]+.004,.529,y+.005,.008,.010,"#A9B5C4",.8)
        txt(.565,y,t,ha="right",va="center",size=10,weight="bold")
        start = 0
        segments = [(counts[t,c], colors[c]) for c in CLASSES]
        segments += [(LIMIT-totals[t],gray)]
        for j,(n,color) in enumerate(segments):
            if not n:
                continue
            ax.add_patch(Rectangle((x(start),y-.027),x(n)-x0,.054,color=color,lw=0))
            mid = x(start+n/2)
            if n < 18:
                ax.annotate(str(n),(mid,y-.027),xytext=(mid,y-.053),ha="center",
                            va="top", fontsize=8,arrowprops={"arrowstyle":"-","lw":.6})
            else:
                txt(mid,y,str(n),ha="center",va="center",size=9,
                    color="#182532" if j==3 or (j==0 and color=="#DB9A27") else "white")
            start += n
        txt(x(totals[t]),y+.037,f"{totals[t]} supported",ha="center",va="bottom",size=8,weight="bold")
    handles = [Patch(color=c,label=s) for s,c in zip(
        ("Experimental only","Both searches","Predicted only","No support in either search"),
        (*palette,gray))]
    ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(.51,.173),
              frameon=False,ncol=2,fontsize=9)
    txt(.035,.039,"Curved guides link corresponding tails; guide widths do not encode counts. "
        "Gray bar segments indicate no qualifying search support, not biological absence.",size=8.1)
    for ext in ("png","pdf","svg"):
        fig.savefig(out.with_suffix("."+ext),dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flow",type=Path,required=True,help="195A figure-source TSV")
    p.add_argument("--outdir",type=Path,required=True)
    args = p.parse_args()
    data = load(args.flow)
    args.outdir.mkdir(parents=True,exist_ok=True)
    for name,palette in PALETTES.items():
        render(data,palette,args.outdir/f"195F_Connected_Coverage_{name}_Editable")
    counts, totals, _, _ = data
    for t in SHARED:
        print(t, *(counts[t,c] for c in CLASSES), LIMIT-totals[t], sep="\t")


if __name__ == "__main__":
    main()
