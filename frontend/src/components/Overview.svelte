<script>
  import { bindChart } from "../lib/echart.js";

  let { composites } = $props();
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
    if (!chart || !composites) return;
    const data = composites.map((c) => ({
      value: [c.hoyer, c.top_eigval, c.nnz, c.id],
      name: String(c.id),
    }));
    const nnzs = composites.map((c) => c.nnz);
    chart.set({
      backgroundColor: "transparent",
      grid: { left: 60, right: 90, top: 30, bottom: 56 },
      tooltip: {
        formatter: (p) =>
          `<b>composite ${p.value[3]}</b><br>hoyer: ${p.value[0].toFixed(3)}<br>top |λ|: ${p.value[1].toFixed(3)}<br>nnz: ${p.value[2]}`,
      },
      xAxis: {
        type: "value", name: "hoyer", nameLocation: "middle", nameGap: 30,
        axisLabel: { fontSize: 10, color: "#888" }, nameTextStyle: { fontSize: 11, color: "#888" },
      },
      yAxis: {
        type: "value", name: "top |λ|", nameLocation: "middle", nameGap: 40,
        axisLabel: { fontSize: 10, color: "#888" }, nameTextStyle: { fontSize: 11, color: "#888" },
      },
      visualMap: {
        type: "continuous",
        min: Math.min(...nnzs), max: Math.max(...nnzs),
        dimension: 2, right: 10, top: "center", calculable: true, orient: "vertical",
        inRange: { color: ["#fde68a", "#f59e0b", "#dc2626"] },
        textStyle: { fontSize: 9, color: "#888" },
        text: ["nnz", ""],
      },
      series: [{
        type: "scatter",
        data,
        symbolSize: 16,
        emphasis: { focus: "self", scale: 1.4, itemStyle: { borderColor: "#000", borderWidth: 1 } },
      }],
    });
    chart.off("click");
    chart.on("click", (params) => navigate(params.value[3]));
  });
</script>

<div bind:this={node} class="w-full h-full min-h-64"></div>
