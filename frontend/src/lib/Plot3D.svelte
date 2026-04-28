<script>
  import Plotly from "plotly.js-dist-min";

  let { points } = $props();
  let node;

  $effect(() => {
    if (!node || !points) return;
    Plotly.react(node, [{
      type: "scatter3d",
      mode: "markers",
      x: points.x, y: points.y, z: points.z,
      marker: {
        size: 3, color: points.intensity,
        colorscale: [[0, "#ffffff"], [1, "#1d4ed8"]], showscale: false,
      },
      text: points.token,
      hovertemplate: "<b>%{text}</b><extra></extra>",
    }, {
      type: "scatter3d", mode: "markers",
      x: [0], y: [0], z: [0],
      marker: { size: 12, color: "#171717" },
      hovertemplate: "origin<extra></extra>", showlegend: false,
    }], {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      scene: {
        xaxis: { visible: false }, yaxis: { visible: false }, zaxis: { visible: false },
        bgcolor: "rgba(0,0,0,0)",
      },
      margin: { l: 0, r: 0, t: 0, b: 0 },
    }, { displayModeBar: false, responsive: true });
  });
</script>

<div bind:this={node} class="w-full h-full"></div>
