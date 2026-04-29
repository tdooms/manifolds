"""Shared visual constants and a single ``style()`` helper applied at the end of every
``render()``. Centralising this gives every figure the same typography, gridlines, and
margins so the four main figures sit together as a coherent set.
"""
COLORS = {
    "combined": "#087F8C",
    "mixed":    "#C2514E",
    "ordered":  "#D97A4F",                                                  # warm orange (was yellow-orange #FF9505)
    "vanilla":  "#5C7AA8",                                                  # cool slate (was yellow-green #99C24E)
    "baseline": "#666666",
    "reordered": "#666666",
}

FONT = {"family": "Inter", "size": 13, "weight": 500, "color": "#282828"}

# Sequential heatmap — cool slate-to-teal gradient. No yellow, no warm burn at high
# values, prints clean on b&w. Mixed red stays the categorical accent for line plots;
# the heatmaps want a quieter palette so the values do the work, not the colour.
SEQUENTIAL = [(0.0, "#F5F7FA"), (0.5, "#5A9DA5"), (1.0, COLORS["combined"])]

# Diverging — combined teal at 0, neutral at 0.5, mixed red at 1. For centred metrics.
DIVERGING = [(0.0, COLORS["combined"]), (0.5, "#F5F1ED"), (1.0, COLORS["mixed"])]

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
