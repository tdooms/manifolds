<script>
  import { bindChart } from "../lib/echart.js";

  let { ids, matrix } = $props();
  const navigate = (id) => {
    const padded = String(id).padStart(5, "0");
    window.location.href = `${import.meta.env.BASE_URL}composite/${padded}`;
  };
  let node;
  let chart = $state(null);

  $effect(() => {
    if (!node) return;
    chart = bindChart(node);
    return () => { chart.dispose(); chart = null; };
  });

  $effect(() => {
    if (!chart || !ids || !matrix) return;
    const labels = ids.map(String);
    const data = [];
    for (let i = 0; i < ids.length; i++) {
      for (let j = 0; j < ids.length; j++) data.push([j, i, matrix[i][j]]);
    }
    chart.set({
      backgroundColor: "transparent",
      grid: { left: 80, right: 80, top: 30, bottom: 70 },
      tooltip: {
        formatter: (p) =>
          `<b>${ids[p.value[1]]}</b> · <b>${ids[p.value[0]]}</b><br>cosine: ${p.value[2].toFixed(3)}`,
      },
      xAxis: {
        type: "category", data: labels, splitArea: { show: true },
        axisLabel: { fontSize: 9, color: "#888", rotate: 60 },
      },
      yAxis: {
        type: "category", data: labels, splitArea: { show: true },
        axisLabel: { fontSize: 9, color: "#888" },
      },
      visualMap: {
        min: -1, max: 1, calculable: true, orient: "vertical", right: 10, top: "center",
        textStyle: { fontSize: 9, color: "#888" },
        inRange: { color: ["#dc2626", "#fef2f2", "#1d4ed8"] },
      },
      series: [{
        type: "heatmap", data,
        emphasis: { itemStyle: { borderColor: "#000", borderWidth: 1 } },
      }],
    });
    chart.off("click");
    chart.on("click", (params) => navigate(ids[params.value[1]]));
  });
</script>

<div bind:this={node} class="w-full h-full min-h-64"></div>
