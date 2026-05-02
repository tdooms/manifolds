"""Shared visual constants and a single ``style()`` helper applied at the end of every
``render()``. Centralising this gives every figure the same typography, gridlines, and
margins so the four main figures sit together as a coherent set.
"""
# ruff: noqa: N806
import math

COLORS = {
    "combined": "#087F8C",
    # Kind keys map to *display* concept colours: dense=red, sparse=purple,
    # identity=blue. Keys keep the internal kind names for backward compat with
    # on-disk checkpoints; see DISPLAY_NAMES below for the paper labels.
    "dense":    "#C2514E",                                                  # warm red (display: dense)
    "mixed":    "#7B5C8E",                                                  # aubergine / muted plum (display: sparse) — same chroma family as slate / terracotta
    "vanilla":  "#5C7AA8",                                                  # cool slate (display: identity)
    "ordered":  "#D97A4F",                                                  # warm orange (was yellow-orange #FF9505)
    "baseline": "#666666",
    "reordered": "#666666",
}

# Paper-facing display names. Internal kind strings are kept (`vanilla`, `mixed`,
# `dense`) for backward compatibility with on-disk checkpoints, but figures and
# legends use these labels instead.
DISPLAY_NAMES = {
    "vanilla": "identity",
    "mixed":   "sparse",
    "dense":   "dense",
}

FONT = {"family": "Inter, Helvetica, Arial, sans-serif", "size": 14, "weight": 500, "color": "#282828"}

# Sequential heatmap — cool slate-to-teal gradient. No yellow, no warm burn at high
# values, prints clean on b&w. Mixed red stays the categorical accent for line plots;
# the heatmaps want a quieter palette so the values do the work, not the colour.
SEQUENTIAL = [(0.0, "#F5F7FA"), (0.5, "#5A9DA5"), (1.0, COLORS["combined"])]

# Vanilla-blue gradient for similarity heatmaps — same hue family as the vanilla line
# colour so similarity panels read together with the bar/pareto figures.
SIMILARITY = [(0.0, "#F5F7FA"), (1.0, COLORS["vanilla"])]

# Diverging — combined teal at 0, neutral at 0.5, mixed red at 1. For centred metrics.
DIVERGING = [(0.0, COLORS["combined"]), (0.5, "#F5F1ED"), (1.0, COLORS["mixed"])]


# --- Smooth HSLuv diverging palette (see https://www.hsluv.org) -------------------
# Cool hue 250 (slight purple-leaning blue), warm hue 15 (slight orange-leaning red),
# saturation 75, endpoint lightness 40, light centre — softer than RdBu.
_M_RGB = (
    (3.240969941904521, -1.537383177570093, -0.498610760293),
    (-0.96924363628087, 1.87596750150772, 0.041555057407175),
    (0.055630079696993, -0.20397695888897, 1.056971514242878),
)
_KAPPA, _EPSILON = 903.2962962, 0.0088564516


def _husl_bounds(L: float) -> list[tuple[float, float]]:
    sub2 = ((L + 16) ** 3) / 1560896 if ((L + 16) ** 3) / 1560896 > _EPSILON else L / _KAPPA
    out = []
    for c in range(3):
        m1, m2, m3 = _M_RGB[c]
        for t in (0, 1):
            top1 = (284517 * m1 - 94839 * m3) * sub2
            top2 = (838422 * m3 + 769860 * m2 + 731718 * m1) * L * sub2 - 769860 * t * L
            bot = (632260 * m3 - 126452 * m2) * sub2 + 126452 * t
            out.append((top1 / bot, top2 / bot))
    return out


def _husl_to_rgb(h: float, s: float, lightness: float) -> tuple[float, float, float]:
    """HSLuv (hue 0–360, saturation 0–100, lightness 0–100) → linear sRGB in [0, 1]."""
    if lightness > 99.9999999:
        return (1.0, 1.0, 1.0)
    if lightness < 0.0000001:
        return (0.0, 0.0, 0.0)
    th = math.radians(h)
    lengths = []
    for m, b in _husl_bounds(lightness):
        denom = math.sin(th) - m * math.cos(th)
        if denom != 0:
            length = b / denom
            if length > 0:
                lengths.append(length)
    C = (min(lengths) if lengths else 0) / 100 * s
    U, V = math.cos(th) * C, math.sin(th) * C
    var_y_cubed = ((lightness + 16) / 116) ** 3
    var_y = var_y_cubed if var_y_cubed > _EPSILON else lightness / _KAPPA
    Y = var_y * 100
    rx, ry, rz = 95.045, 100.0, 108.905
    rU = 4 * rx / (rx + 15 * ry + 3 * rz)
    rV = 9 * ry / (rx + 15 * ry + 3 * rz)
    vU, vV = U / (13 * lightness) + rU, V / (13 * lightness) + rV
    X = -(9 * Y * vU) / ((vU - 4) * vV - vU * vV)
    Z = (9 * Y - 15 * vV * Y - vV * X) / (3 * vV)
    rgb = [_M_RGB[i][0] * X / 100 + _M_RGB[i][1] * Y / 100 + _M_RGB[i][2] * Z / 100
           for i in range(3)]
    def _gamma(c):
        c = max(0.0, min(1.0, c))
        return 1.055 * (c ** (1 / 2.4)) - 0.055 if c > 0.0031308 else 12.92 * c
    return tuple(_gamma(c) for c in rgb)


def _smooth_diverging(*, h_cool: float = 250, h_warm: float = 15, sat: float = 75,
                      l_end: float = 40, l_centre: float = 95, n: int = 64) -> list:
    """Build a plotly colorscale per the HSLuv recipe — endpoints at lightness ``l_end``
    saturated to ``sat``, fading through a near-white centre at lightness ``l_centre``."""
    stops = []
    for i in range(n):
        t = i / (n - 1)
        if t < 0.5:                                                           # cool side: dark colour → light centre
            u = t * 2
            r, g, b = _husl_to_rgb(h_cool, sat * (1 - u), l_end + (l_centre - l_end) * u)
        else:                                                                  # warm side: light centre → dark colour
            u = (t - 0.5) * 2
            r, g, b = _husl_to_rgb(h_warm, sat * u, l_centre - (l_centre - l_end) * u)
        stops.append([t, f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"])
    return stops


SMOOTH_DIVERGING = _smooth_diverging()

GRID = "#EFEAE5"                                                            # gridline tone
BG   = "#FAF7F4"                                                            # plot background tone


def style(fig, *, width: int = 600, height: int = 400, showlegend: bool = False):
    """Apply the shared layout to a figure: paper-coherent typography, soft grids,
    no zero lines, tight margins. Call once at the end of ``render()``.
    """
    fig.update_layout(
        font=FONT, plot_bgcolor=BG, paper_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        width=width, height=height,
        showlegend=showlegend,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#999")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#999")
    return fig
