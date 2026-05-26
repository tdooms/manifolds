"""Plotly theme + figure-shared colour constants. Importing this module
registers the ``paper`` template and sets it as the default — every figure
built afterwards inherits font, gridlines, background, and margins."""
import plotly.graph_objects as go
import plotly.io as pio

# Per-kind hues — full saturation for lines/bars; also the dark end of each kind's
# sequential heatmap palette (paired with BG).
COLORS = {
    "quadratic": "#C2514E",
    "composite": "#7B5C8E",
    "atomic":    "#5C7AA8",
    "baseline":      "#7A7A7A",
}

# INK: body text + axis chrome (vary via opacity). BG: plot background + heatmap light end.
INK = "#282828"
BG = "#FAF7F4"

pio.templates["paper"] = go.layout.Template(
    layout={
        "font": {"family": "Inter, Helvetica, Arial, sans-serif", "size": 14,
                 "weight": 500, "color": INK},
        "plot_bgcolor": BG, "paper_bgcolor": "white",
        "margin": {"l": 60, "r": 10, "t": 30, "b": 50},
        "xaxis": {"gridcolor": "rgba(40, 40, 40, 0.06)", "zeroline": False,
                  "linecolor": "rgba(40, 40, 40, 0.4)"},
        "yaxis": {"gridcolor": "rgba(40, 40, 40, 0.06)", "zeroline": False,
                  "linecolor": "rgba(40, 40, 40, 0.4)"},
    },
)
pio.templates.default = "paper"
