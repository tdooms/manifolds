"""Plotly theme + figure-shared constants. Importing this module registers the
``paper`` template and sets it as the default — every figure built afterwards
inherits font, gridlines, background, and margins. No per-figure ``style()`` call.
"""
import plotly.graph_objects as go
import plotly.io as pio

# Per-kind line/bar colours. Keys are the on-disk kind names (vanilla / mixed / dense),
# values are the paper-facing display palette (identity blue, sparse aubergine, dense red).
COLORS = {
    "combined": "#087F8C",
    "dense":    "#C2514E",
    "mixed":    "#7B5C8E",
    "vanilla":  "#5C7AA8",
    "ordered":  "#D97A4F",
    "baseline": "#666666",
    "reordered": "#666666",
}

# Paper-facing labels for the same on-disk kind keys.
DISPLAY_NAMES = {"vanilla": "identity", "mixed": "sparse", "dense": "dense"}

# Single shared sequential palette for all heatmaps. Kind identity travels via the
# subplot title, not a tinted colorscale — the user's "consistent palette" ask.
HEAT = [(0.0, "#F5F7FA"), (1.0, COLORS["combined"])]

# α-sweep grid for the hsweep checkpoints (used by similarity, pareto).
HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

pio.templates["paper"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=14,
                  weight=500, color="#282828"),
        plot_bgcolor="#FAF7F4", paper_bgcolor="white",
        # Default margin leaves room for axis titles + ticks; tight figures override.
        margin=dict(l=60, r=10, t=30, b=50),
        xaxis=dict(gridcolor="#EFEAE5", zeroline=False, linecolor="#999"),
        yaxis=dict(gridcolor="#EFEAE5", zeroline=False, linecolor="#999"),
    ),
)
pio.templates.default = "paper"
