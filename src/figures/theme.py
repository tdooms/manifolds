"""Plotly theme + figure-shared constants. Importing this module registers the
``paper`` template and sets it as the default — every figure built afterwards
inherits font, gridlines, background, and margins.

Six values total: four kind hues plus two neutrals (``INK`` for text and chrome,
``BG`` for the warm backdrop and the light end of each kind's heatmap palette).
Tiered opacity, derived inline at the call site, covers anything in between.
"""
import plotly.graph_objects as go
import plotly.io as pio

# Per-kind hues — full saturation for lines/bars; also the dark end of each kind's
# sequential heatmap palette (paired with BG).
COLORS = {
    "dense":    "#C2514E",
    "sparse":   "#7B5C8E",
    "identity": "#5C7AA8",
    "topk":     "#7A7A7A",
}

INK = "#282828"                                                             # body text + axis chrome (varied via opacity)
BG  = "#FAF7F4"                                                             # plot background + heatmap light end

# α-sweep grid for the hsweep checkpoints.
HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

pio.templates["paper"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=14,
                  weight=500, color=INK),
        plot_bgcolor=BG, paper_bgcolor="white",
        margin=dict(l=60, r=10, t=30, b=50),
        xaxis=dict(gridcolor="rgba(40, 40, 40, 0.06)", zeroline=False,
                   linecolor="rgba(40, 40, 40, 0.4)"),
        yaxis=dict(gridcolor="rgba(40, 40, 40, 0.06)", zeroline=False,
                   linecolor="rgba(40, 40, 40, 0.4)"),
    ),
)
pio.templates.default = "paper"
