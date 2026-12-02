"""Write EPS versions of all figures for the PLOS Climate production office (PCLM-D-26-00445).

Figs 1-5 and S2 Fig are drawn by fig_diagrams.py, fig_data.py and fig_results.py. They are redrawn here as
vector EPS, with the same canvas size (7.5 in wide) as the TIFFs and fonts embedded as Type 42.
EPS has no transparency, so semi-transparent fills (the percentile bands in Fig 2) are replaced by the
opaque colours they show on a white background; the figure looks the same.

Figs 6-8 and S1, S3-S6 were retained from the original submission and exist only as images. Their 300-dpi
TIFFs are wrapped losslessly in EPS (PostScript level 3, Flate-compressed RGB), at the same size.

Output folder: ../figures/eps (set KGCBA_EPS to change it).   Usage:  python fig_eps.py
"""
import os, sys, math, zlib, base64, tempfile, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
OUTDIR = os.environ.get("KGCBA_EPS", os.path.join(ROOT, "figures", "eps")); os.makedirs(OUTDIR, exist_ok=True)
os.environ.setdefault("KGCBA_FIGS", tempfile.mkdtemp())          # keep figstyle's PNG/TIFF folder out of the repository
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.image import AxesImage
from PIL import Image
import figstyle
plt.rcParams["ps.fonttype"] = 42                                 # embed TrueType glyphs (Type 42) rather than Type 3
warnings.filterwarnings("error", message=".*does not support transparency.*")

written = []

def _blend(rgba, under):
    a = rgba[3]; return tuple(a * np.asarray(rgba[:3]) + (1 - a) * np.asarray(under))

def flatten_alpha(fig):
    """Replace semi-transparent fills by their opaque appearance. Within an axes, fills are composited in
    drawing order, each over the previous one (the nested 10-90 and 25-75 percentile bands of Fig 2)."""
    for ax in fig.axes:
        under = (1.0, 1.0, 1.0); fills = []
        for c in sorted(ax.collections, key=lambda c: c.get_zorder()):
            fc = c.get_facecolor()
            if len(fc) == 0 or fc[0][3] >= 1: continue
            if len(c.get_paths()) == 0:                           # empty proxy used only for the legend
                c.set_facecolor(_blend(fc[0], (1, 1, 1))); c.set_alpha(1); continue
            fills.append((c, tuple(fc[0])))
            new = _blend(fc[0], under); c.set_facecolor(new); c.set_alpha(1); under = new
        # The gridlines lay under the semi-transparent fills and showed through them, tinted. Redraw each
        # gridline on top of each fill, clipped to that fill and in the tinted colour it had there.
        grid = [g for g in ax.yaxis.get_gridlines() if g.get_visible()]
        if fills and grid:
            xl, yl = ax.get_xlim(), ax.get_ylim()
            lo, hi = sorted(yl); locs = [v for v in ax.yaxis.get_majorticklocs() if lo <= v <= hi]
            col, lw = matplotlib.colors.to_rgb(grid[0].get_color()), grid[0].get_linewidth()
            for c, rgba in fills:
                col = _blend(rgba, col)
                for v in locs:
                    ln = ax.plot([0, 1], [v, v], transform=ax.get_yaxis_transform(), color=col, lw=lw, zorder=c.get_zorder() + 0.01)[0]
                    ln.set_clip_path(c.get_paths()[0], ax.transData)
            ax.set_xlim(xl); ax.set_ylim(yl)
    for leg in list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]:
        for h in leg.legend_handles:
            if isinstance(h, Patch) and h.get_facecolor()[3] < 1:
                h.set_facecolor(_blend(h.get_facecolor(), (1, 1, 1))); h.set_alpha(1)
    hidden = [l.legendPatch for l in list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()] if not l.get_frame_on()]
    left = [o for o in fig.findobj() if o.get_visible() and not any(o is p for p in hidden)
            and (getattr(o, "get_alpha", lambda: None)() or 1) < 1]       # frames of frameless legends are never drawn
    assert not left, left

def save_eps(fig, name):
    flatten_alpha(fig)
    for im in fig.findobj(AxesImage): im.set_interpolation("none")  # write the 7x7 heat map cells as-is, not resampled to 300 dpi
    path =os.path.join(OUTDIR, name + ".eps")
    fig.savefig(path, format="eps", facecolor="white")          # same canvas as the TIFF (no tight bounding box)
    plt.close(fig); written.append(name); return path

figstyle.save = save_eps

def run(script, stop_marker=None):
    path = os.path.join(HERE, script); src = open(path).read()
    if stop_marker:
        assert stop_marker in src, (script, stop_marker); src = src.split(stop_marker)[0]
    exec(compile(src, path, "exec"), {"__file__": path, "__name__": "__main__"})

run("fig_diagrams.py")                                            # Fig 1, Fig 3
run("fig_data.py")                                                # Fig 2, S2 Fig
run("fig_results.py", "# ------------------------------------------------ Figures retained")   # Fig 4, Fig 5
assert sorted(written) == ["Fig1", "Fig2", "Fig3", "Fig4", "Fig5", "S2_Fig"], written

def tiff_to_eps(src, dst, title, dpi=300):
    """Lossless EPS (level 3) of an RGB image: Flate-compressed, ASCII85-encoded, at the TIFF's print size."""
    im = Image.open(src).convert("RGB"); w, h = im.size
    wpt, hpt = w * 72 / dpi, h * 72 / dpi
    a85 = base64.a85encode(zlib.compress(im.tobytes(), 9), wrapcol=76).decode("ascii")
    data = "\n".join(" " + line for line in a85.splitlines())  # leading space: no data line can look like a DSC comment
    eps = (f"%!PS-Adobe-3.0 EPSF-3.0\n%%Title: {title}\n%%Creator: kg-cba-pclm-revision/analysis/fig_eps.py\n"
           f"%%BoundingBox: 0 0 {math.ceil(wpt)} {math.ceil(hpt)}\n%%HiResBoundingBox: 0 0 {wpt:.4f} {hpt:.4f}\n"
           "%%LanguageLevel: 3\n%%Pages: 1\n%%EndComments\n%%Page: 1 1\n"
           f"gsave\n{wpt:.4f} {hpt:.4f} scale\n/DeviceRGB setcolorspace\n"
           f"<< /ImageType 1 /Width {w} /Height {h} /BitsPerComponent 8 /Decode [0 1 0 1 0 1]\n"
           f"   /ImageMatrix [{w} 0 0 -{h} 0 {h}]\n   /DataSource currentfile /ASCII85Decode filter /FlateDecode filter >> image\n"
           f"{data}~>\ngrestore\nshowpage\n%%Trailer\n%%EOF\n")
    open(dst, "w").write(eps)

RASTER = {"Fig6": "figures/Fig6.tif", "Fig7": "figures/Fig7.tif", "Fig8": "figures/Fig8.tif",
          "S1_Fig": "supporting_information/S1_Fig.tif", "S3_Fig": "supporting_information/S3_Fig.tif",
          "S4_Fig": "supporting_information/S4_Fig.tif", "S5_Fig": "supporting_information/S5_Fig.tif",
          "S6_Fig": "supporting_information/S6_Fig.tif"}
for name, rel in RASTER.items():
    tiff_to_eps(os.path.join(ROOT, rel), os.path.join(OUTDIR, name + ".eps"), name); written.append(name)

for name in sorted(written): print(name, os.path.getsize(os.path.join(OUTDIR, name + ".eps")) // 1024, "KB")
