<script>
  import * as echarts from "echarts";

  let { values, labels = null, title = "" } = $props();
  let node;
  let chart;

  $effect(() => {
    if (!node) return;
    chart = chart ?? echarts.init(node);
    chart.setOption({
      backgroundColor: "transparent",
      title: { text: title, textStyle: { color: "#525252", fontSize: 11, fontWeight: "normal" } },
      grid: { left: 30, right: 10, top: 24, bottom: 20 },
      xAxis: { type: "category", data: labels ?? values.map((_, i) => i), axisLabel: { fontSize: 9, color: "#525252" } },
      yAxis: { type: "value", axisLabel: { fontSize: 9, color: "#525252" } },
      series: [{ type: "bar", data: values, itemStyle: { color: "#2563eb" } }],
    });
  });

  $effect(() => () => chart?.dispose());
</script>

<div bind:this={node} class="w-full h-full min-h-32"></div>
