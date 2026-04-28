<script>
  import { bindChart } from "../lib/echart.js";

  let { values, title = "" } = $props();
  let node;
  let chart = $state(null);

  $effect(() => {
    if (!node) return;
    chart = bindChart(node);
    return () => { chart.dispose(); chart = null; };
  });

  $effect(() => {
    if (!chart || !values) return;
    chart.set({
      backgroundColor: "transparent",
      title: title ? { text: title, textStyle: { color: "#888", fontSize: 11, fontWeight: "normal" } } : undefined,
      grid: { left: 32, right: 10, top: title ? 26 : 8, bottom: 18 },
      tooltip: { trigger: "axis", formatter: (p) => `λ<sub>${p[0].dataIndex}</sub> = ${p[0].value.toFixed(4)}` },
      xAxis: { type: "category", show: false, data: values.map((_, i) => i) },
      yAxis: { type: "value", axisLabel: { fontSize: 9, color: "#888" } },
      series: [{
        type: "bar",
        data: values.map((v) => ({
          value: v,
          itemStyle: { color: v >= 0 ? "#1d4ed8" : "#dc2626" },
        })),
        barWidth: "85%",
      }],
    });
  });
</script>

<div bind:this={node} class="w-full h-full min-h-32"></div>
