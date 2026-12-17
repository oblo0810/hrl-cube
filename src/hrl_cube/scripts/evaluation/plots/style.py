"""Matplotlib styling that matches the Typst thesis template.

A figure blends into a document when three things agree: the typeface, the type
size, and the scale it is placed at. The third is the one that is usually got
wrong, and it silently breaks the other two -- a figure drawn 8 inches wide and
placed at ``width: 100%`` in a 6.1 inch text block is scaled by 0.79, so its
11pt labels arrive as 8.7pt and no amount of font matching will hide it.

So the rule here is: draw at exactly the text width, place at ``width: 100%``,
and never crop. Then the scale factor is 1 and a point in the figure is a point
on the page.

Usage::

    from hrl_cube.scripts.evaluation.plots import style

    style.apply()
    fig, ax = plt.subplots(figsize=style.figure_size(aspect=0.55))
    ...
    style.save(fig, "figures/solve_rate")

and in Typst::

    #figure(
      image("figures/solve_rate.svg", width: 100%),
      caption: [...],
    )
"""

from __future__ import annotations

import glob
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

# -- the template's own numbers -------------------------------------------------
#
# Measured from the template rather than guessed, by asking Typst for the size of
# the text block (see ``measure_text_width_pt``). A4 minus the binding margins --
# inside 30mm, outside 25mm -- leaves 155mm, which is 439.37pt at 72pt/inch.
# ``measure_text_width_pt`` re-derives it if the template's margins ever change.
TEXT_WIDTH_PT = 439.37
TEXT_HEIGHT_PT = 685.98

PT_PER_INCH = 72.0
TEXT_WIDTH_IN = TEXT_WIDTH_PT / PT_PER_INCH  # 6.102 in
TEXT_HEIGHT_IN = TEXT_HEIGHT_PT / PT_PER_INCH

# ``font-size: 11pt`` in lib/thesis.typ, and ``0.92em`` for figure captions.
FONT_SIZE_PT = 11.0
CAPTION_SIZE_PT = 0.92 * FONT_SIZE_PT  # 10.12
SMALL_SIZE_PT = 9.5

# Typst ships Libertinus Serif inside its own binary, so it is not necessarily
# installed system-wide -- and matplotlib can only use fonts it can find on disk.
# Linux Libertine O is the typeface Libertinus was forked from and is close enough
# that a reader will not notice; DejaVu Serif is the last resort and will be
# obvious, so falling back to it warns.
SERIF_PREFERENCE = ("Libertinus Serif", "Linux Libertine O", "DejaVu Serif")
MONO_FAMILY = "DejaVu Sans Mono"  # ``mono-font`` in the template

FONT_SEARCH_DIRS = (
    "/usr/share/fonts/opentype/linux-libertine",
    "/usr/share/fonts/opentype/libertinus",
    "/usr/share/fonts/truetype/libertinus",
    "~/.local/share/fonts",
    "~/.fonts",
)

# -- colours -------------------------------------------------------------------
#
# Taken from the template so figures and prose share a palette: the link colour
# is its only real accent, and the rules are grey ramps.
INK = "#000000"
ACCENT = "#1a4a7a"  # show link: set text(fill: rgb("#1a4a7a"))
RULE = "#d9d9d9"  # luma(85%), the raw-block stroke
RULE_STRONG = "#b3b3b3"  # luma(70%), the running-head rule
PANEL = "#f7f7f7"  # luma(97%), the raw-block fill

# One colour per worker, held fixed across every figure in the thesis so a colour
# means the same thing in chapter 6 as it does in the appendix. Chosen from the
# Okabe-Ito colourblind-safe set, darkened towards the template's accent so they
# sit comfortably next to a serif text face and survive greyscale printing.
WORKER_COLORS = {
    "net": ACCENT,  # the learned worker -- the system under test
    "pdb": "#b8541a",  # exact domain knowledge
    "split": "#2e7d5b",  # the hybrid
}

# One colour per condition, for figures that compare conditions under a single
# worker. Held fixed per condition like the worker colours, never assigned by
# position. The hues are a validated colourblind-safe categorical set; the
# assignment keeps the comparisons the thesis actually draws apart under every
# colour-vision type (checked all-pairs on a white page): the manager variants
# (blue/orange/aqua), the manager against the baselines (blue/yellow/green/pink)
# and each hybrid against its static or manager twin. All seven at once cannot
# be separated -- violet sits close to blue and green to orange -- so a figure
# that needs every condition should be split, not squeezed.
CONDITION_COLORS = {
    "manager": "#2a78d6",
    "manager_backtrack": "#eb6834",
    "manager_hybrid": "#1baf7a",
    "static": "#eda100",
    "random": "#008300",
    "no_hrl": "#e87ba4",
    "static_hybrid": "#6250d6",
}

# Baselines are the same shape of thing in every figure, so they get one look.
CONDITION_STYLES = {
    "manager": {"linestyle": "-", "marker": "o"},
    "static": {"linestyle": "--", "marker": "X"},
    "random": {"linestyle": "--", "marker": "s"},
    "no_hrl": {"linestyle": ":", "marker": "^"},
    "manager_backtrack": {"linestyle": "-.", "marker": "D"},
    "manager_hybrid": {"linestyle": "-", "marker": "v"},
    "static_hybrid": {"linestyle": "--", "marker": "P"},
}

NEUTRAL = "#6b6b6b"

# German display names, because the document is set with ``language: "de"``.
# Kept beside the colours so every figure names a thing the same way and the
# wording can be changed in one place when the thesis settles on its terms.
WORKER_LABELS = {
    "net": "Gelerntes Netz",
    "pdb": "Musterdatenbank",
    "split": "Kombiniert",
}

# Same names as the thesis text (chapter 4/5), so legend and caption agree.
CONDITION_LABELS = {
    "manager": "DNN-Manager",
    "static": "Statischer Manager",
    "random": "Random-Manager",
    "no_hrl": "One-Shot-Manager",
    "manager_backtrack": "DNN-Manager mit Backtracking",
    "manager_hybrid": "DNN-Manager, hybrid",
    "static_hybrid": "Statischer Manager, hybrid",
}

# Shorter forms, for an axis where the full name would not fit.
CONDITION_LABELS_SHORT = {
    "manager": "DNN",
    "static": "Statisch",
    "random": "Random",
    "no_hrl": "One-Shot",
    "manager_backtrack": "Backtracking",
    "manager_hybrid": "Hybrid",
    "static_hybrid": "Stat. hybrid",
}


def worker_label(worker: str) -> str:
    """Display name for a worker kind."""
    return WORKER_LABELS.get(worker, worker)


def condition_label(condition: str, short: bool = False) -> str:
    """Display name for an evaluation condition."""
    table = CONDITION_LABELS_SHORT if short else CONDITION_LABELS
    return table.get(condition, condition)


# Where the thesis lives, for ``measure_text_width_pt``. Overridable because the
# plotting code must never *require* the paper repo to be present -- a figure has
# to be reproducible from a results file and nothing else.
DEFAULT_PAPER_DIR = Path("~/Documents/Studium/Bachelor/hrl_cube_paper").expanduser()


def register_fonts(search_dirs=FONT_SEARCH_DIRS) -> list[str]:
    """Make the serif candidates visible to matplotlib, by file.

    ``addfont`` is used rather than relying on the font cache, which is built
    once and goes stale exactly when a font has just been installed to fix this
    problem.

    Returns:
        The family names now available from ``SERIF_PREFERENCE``, in preference
        order.
    """
    for directory in search_dirs:
        base = Path(directory).expanduser()
        if not base.is_dir():
            continue
        for pattern in ("*.otf", "*.ttf"):
            for path in glob.glob(str(base / "**" / pattern), recursive=True):
                try:
                    font_manager.fontManager.addfont(path)
                except Exception:
                    # A font file matplotlib cannot parse is not worth failing a
                    # plot over; the preference list below reports what is left.
                    continue

    available = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in SERIF_PREFERENCE if name in available]


def resolve_serif() -> str:
    """The best available serif family, warning when it is not the real one."""
    found = register_fonts()
    if not found:
        warnings.warn(
            "No thesis serif font found; figures will not match the document. "
            "Install Libertinus (https://github.com/alerque/libertinus/releases) "
            "into ~/.local/share/fonts.",
            stacklevel=2,
        )
        return "DejaVu Serif"

    best = found[0]
    if best != SERIF_PREFERENCE[0]:
        warnings.warn(
            f"Using {best!r}; the template sets {SERIF_PREFERENCE[0]!r}. Typst "
            "embeds that font, so it renders in the PDF but is not installed "
            "system-wide. Install Libertinus into ~/.local/share/fonts for an "
            "exact match.",
            stacklevel=2,
        )
    return best


def measure_text_width_pt(paper_dir: Path | str = DEFAULT_PAPER_DIR) -> tuple[float, float]:
    """Ask Typst for the real size of the text block, in points.

    Compiles a throwaway document against the thesis template and reads the size
    back out with ``typst query``, so the figure width tracks the template
    instead of a constant copied out of it. Falls back to the measured constants
    when the paper or typst is not around -- plots must not depend on either.

    Returns:
        ``(width_pt, height_pt)``.
    """
    lib = Path(paper_dir).expanduser() / "lib" / "thesis.typ"
    if not lib.is_file():
        return TEXT_WIDTH_PT, TEXT_HEIGHT_PT

    probe = (
        f'#import "{lib}": thesis\n'
        "#show: thesis.with(binding: true)\n"
        "= Probe\n"
        "#layout(size => [#metadata((width: size.width, height: size.height))"
        " <figure-metrics>])\n"
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.typ"
            path.write_text(probe)
            out = subprocess.run(
                ["typst", "query", "--root", "/", str(path),
                 "<figure-metrics>", "--field", "value"],
                capture_output=True, text=True, check=True, timeout=60,
            ).stdout
        entry = json.loads(out)[0]
        return (
            float(entry["width"].removesuffix("pt")),
            float(entry["height"].removesuffix("pt")),
        )
    except Exception:
        return TEXT_WIDTH_PT, TEXT_HEIGHT_PT


def figure_size(
    fraction: float = 1.0,
    aspect: float = 0.618,
    width_pt: float | None = None,
) -> tuple[float, float]:
    """Figure size in inches for a figure placed at ``width: fraction * 100%``.

    Args:
        fraction: Share of the text width the figure is placed at. Must match
            the ``width`` in the Typst ``image`` call, or the scale factor stops
            being 1 and the type size in the figure stops matching the page.
        aspect: Height as a multiple of width. The default is 1/phi.
        width_pt: Text width to use; defaults to the template's.
    """
    width_in = (width_pt or TEXT_WIDTH_PT) / PT_PER_INCH * fraction
    return (width_in, width_in * aspect)


def apply(serif: str | None = None) -> None:
    """Install the thesis look as the matplotlib default."""
    family = serif or resolve_serif()

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [family],
        "font.monospace": [MONO_FAMILY],
        "font.size": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "xtick.labelsize": CAPTION_SIZE_PT,
        "ytick.labelsize": CAPTION_SIZE_PT,
        "legend.fontsize": CAPTION_SIZE_PT,
        "figure.titlesize": FONT_SIZE_PT,
        # Maths in labels should match the body face, not matplotlib's default
        # Computer Modern sans.
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        # The custom fontset loads every slot, and the default calligraphic
        # one asks for a "cursive" family no Linux install has.
        "mathtext.cal": f"{family}:italic",

        # The template draws rules at 0.5pt; anything heavier reads as a frame.
        "axes.linewidth": 0.6,
        "axes.edgecolor": RULE_STRONG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": RULE,
        "grid.linewidth": 0.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": RULE_STRONG,
        "ytick.color": RULE_STRONG,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,

        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "axes.prop_cycle": mpl.cycler(color=list(WORKER_COLORS.values())),

        "legend.frameon": False,
        # A figure carries its explanation in the Typst caption, so an in-figure
        # title would duplicate it and show up twice in the list of figures.
        "figure.titleweight": "normal",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",

        # Layout is solved inside the fixed figure size instead of by cropping.
        # ``bbox_inches="tight"`` would change the saved width to whatever the
        # labels happened to need, which is the one thing that must not vary.
        "figure.constrained_layout.use": True,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,

        # Glyphs as outlines: the SVG then renders identically whatever fonts the
        # machine compiling the Typst document happens to have. Set this to
        # "none" to keep the text selectable, at the cost of that guarantee.
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "pdf.compression": 6,
    })


def save(fig, path: str | Path, formats=("svg", "pdf")) -> list[Path]:
    """Write a figure for inclusion, without cropping it.

    ``path`` is given without an extension; one file is written per format. SVG
    is the one to include -- Typst renders it natively -- and the PDF is there
    for anything else that wants a vector copy.
    """
    stem = Path(path)
    stem.parent.mkdir(parents=True, exist_ok=True)

    written = []
    for fmt in formats:
        out = stem.with_suffix(f".{fmt}")
        # bbox/pad come from rcParams on purpose: see ``apply``.
        fig.savefig(out, format=fmt)
        written.append(out)
    return written


def decimal_comma(ax, axis: str = "both", places: int = 1) -> None:
    """German decimal separators on tick labels.

    The thesis is set with ``language: "de"``, where 21,2 is correct and 21.2 is
    not. Applied per axis rather than globally because it depends on the scale --
    a log axis or an integer count does not want it.
    """
    def fmt(value, _pos):
        return f"{value:.{places}f}".replace(".", ",")

    formatter = FuncFormatter(fmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)


def worker_color(worker: str) -> str:
    """Colour for a worker kind, falling back to neutral grey."""
    return WORKER_COLORS.get(worker, NEUTRAL)


def condition_color(condition: str) -> str:
    """Colour for an evaluation condition, falling back to neutral grey."""
    return CONDITION_COLORS.get(condition, NEUTRAL)


def condition_style(condition: str) -> dict:
    """Line and marker for an evaluation condition."""
    return dict(CONDITION_STYLES.get(condition, {"linestyle": "-", "marker": "o"}))
