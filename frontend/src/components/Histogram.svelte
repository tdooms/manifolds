<script>
  import { bindChart } from "../lib/echart.js";

  let { counts, edges, title = "" } = $props();
  let node;
  let chart = $state(null);

  $effect(() => {
    if (!node) return;
    chart = bindChart(node);
    return () => { chart.dispose(); chart = null; };
  });

  $effect(() => {
    if (!chart || !counts || !edges) return;
    const centers = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);
    chart.set({
      backgroundColor: "transparent",
      title: title ? { text: title, textStyle: { color: "#888", fontSize: 11, fontWeight: "normal" } } : undefined,
      grid: { left: 36, right: 12, top: title ? 26 : 8, bottom: 22 },
      tooltip: { trigger: "axis", formatter: (p) => `h ≈ ${centers[p[0].dataIndex].toFixed(3)}<br>count: ${p[0].value}` },
      xAxis: {
        type: "category",
        data: centers.map((c) => c.toFixed(2)),
        axisLabel: { fontSize: 9, color: "#888", interval: Math.max(0, Math.floor(centers.length / 6) - 1) },
      },
      yAxis: { type: "value", axisLabel: { fontSize: 9, color: "#888" } },
      series: [{
        type: "bar",
        data: counts.map((c, i) => ({
          value: c,
          itemStyle: { color: centers[i] >= 0 ? "#1d4ed8" : "#dc2626" },
        })),
        barWidth: "100%",
      }],
    });
  });
</script>

<div bind:this={node} class="w-full h-full min-h-32"></div>
