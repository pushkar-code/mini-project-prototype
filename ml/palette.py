"""
Chart colours, shared by the matplotlib figures (ml/evaluate.py) and the
Streamlit dashboard, so a model is the same colour everywhere.

VALIDATED, NOT CHOSEN BY EYE
----------------------------
The categorical slots below were checked with a colour-vision validator on
the white chart surface:

  3 slots (#257de0, #f47230, #00b894), all pairs
    lightness band  PASS
    chroma floor    PASS
    CVD separation  PASS  worst pair ΔE 12.6 (deuteranopia), 10.8 (tritanopia)
    normal vision   PASS  worst pair ΔE 23.0
    contrast        WARN  orange 2.88:1 and aqua 2.54:1 are below 3:1

The contrast warning obliges "relief": every chart using these colours must
carry visible value labels or an accompanying table. Both are provided — bars
are directly labelled and experiments/comparison.csv is shown as a table — so
colour never has to carry a value on its own.

RULES
-----
* Categorical hues are assigned in fixed order and never cycled. A series
  beyond the third would have to fold into "other" or be split into facets.
* Magnitude across categories (for example the seven class probabilities for
  one image) is ONE hue varying in lightness, never seven categorical hues:
  those bars are one series, not seven entities.
* Status colours are reserved for state and always ship with a word, never
  colour alone.
"""
from __future__ import annotations

# ── Categorical series (fixed order, never cycled) ───────────────────────
SERIES: list[str] = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua

SERIES_NAMES = ["blue", "orange", "aqua"]
MAX_SERIES = len(SERIES)


def series_color(i: int) -> str:
    """Colour for series i. Raises past the validated cap rather than cycling."""
    if i >= MAX_SERIES:
        raise ValueError(
            f"Only {MAX_SERIES} validated categorical slots exist; series {i} "
            "would repeat a hue. Fold the extra series into 'other' or facet "
            "the chart instead."
        )
    return SERIES[i]


# ── Sequential ramp (single hue, light -> dark) for magnitude ────────────
BLUE_RAMP: list[str] = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e",
]
# Ordinal marks must stay readable against white: step 250 or darker.
BLUE_ORDINAL_MIN = 3        # index of #84b9f3

# ── Status (reserved; always paired with a word or icon) ─────────────────
STATUS = {
    "good":     "#0aac23",
    "warning":  "#fbb315",
    "serious":  "#f18a59",
    "critical": "#dc3c3d",
}

# ── Chrome and ink ───────────────────────────────────────────────────────
SURFACE      = "#ffffff"
PAGE         = "#f9f9f9"
INK          = "#191919"
INK_SECOND   = "#666666"
GRID         = "#e7e7e7"
AXIS         = "#c2c2c2"
SUCCESS_TEXT = "#006c10"
BORDER       = "rgba(11,11,11,0.10)"

# ── UI chrome: light AND dark, so the app has real contrast in both ──────
# These are interface colours, not data colours — no chart mark uses them.
# Dark values are the validated dark-surface steps from the data-viz skill's
# reference palette (chart surface #191919, page plane #0b0b0b, primary ink
# #efefef, secondary ink #9c9c9c, hairline #303030). The app previously had
# ONLY light-mode hex baked into its CSS: h1/h2/h3 and the page subtitle set
# dark, near-black text with no background of their own, so on Streamlit's
# actual dark theme they sat dark-text-on-dark-page — unreadable. Every colour
# below was checked with the WCAG contrast formula, not by eye.
UI_LIGHT = {
    "slate_bg": "#f8fafc", "slate_surface": "#ffffff", "slate_border": "#e2e8f0",
    "slate_text": "#0f172a", "slate_text_2": "#475569", "slate_text_3": "#5c6b85",
    "teal": "#0d9488", "cobalt": "#2563eb",
}

UI_DARK = {
    "slate_bg": "#0b0b0b", "slate_surface": "#191919", "slate_border": "#303030",
    "slate_text": "#efefef", "slate_text_2": "#9c9c9c", "slate_text_3": "#909090",
    "teal": "#2dd4bf", "cobalt": "#60a5fa",
}

# Backward-compatible alias: existing code that imports UI directly keeps
# working and gets the light palette, same as before this change.
UI = UI_LIGHT

# ── Status pill badges (Classification / dashboard chips) ───────────────
# Light: pale fill + strong saturated text — the design already shipped.
# Dark: a dark TINTED fill + bright saturated text, mirroring that same
# "soft fill, strong text" relationship inverted for a dark surface, rather
# than the flat status-swatch-plus-white-text approach, which measured a
# noticeably weaker fill-vs-text contrast (3.0-4.4 vs 7.2-8.6 achieved here).
PILLS_LIGHT = {
    "good": ("#dcfce7", "#14532d"),
    "warn": ("#fef3c7", "#713f12"),
    "crit": ("#fee2e2", "#7f1d1d"),
    "info": ("#e0edfb", "#11386b"),
}
PILLS_DARK = {
    "good": ("#123524", "#4ade80"),
    "warn": ("#3a2a0c", "#fbbf24"),
    "crit": ("#3a1414", "#fca5a5"),
    "info": ("#0f2744", "#7cb8f5"),
}


def sequential_colors(values, lo_index: int = BLUE_ORDINAL_MIN) -> list[str]:
    """Map magnitudes onto the blue ramp, darkest for the largest value."""
    vals = list(values)
    if not vals:
        return []
    hi, lo = max(vals), min(vals)
    span = (hi - lo) or 1.0
    usable = BLUE_RAMP[lo_index:]
    out = []
    for v in vals:
        idx = int(round((v - lo) / span * (len(usable) - 1)))
        out.append(usable[idx])
    return out


def matplotlib_rc() -> dict:
    """Recessive grid, recessive axes, ink in text tokens."""
    return {
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECOND,
        "xtick.color": INK_SECOND, "ytick.color": INK_SECOND,
        "text.color": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.alpha": 1.0, "legend.frameon": False,
        # Gridlines belong behind the marks; drawn on top they slice the bars.
        "axes.axisbelow": True,
        "figure.autolayout": True,
    }
