<script>
  import { base } from "$app/paths";
  import { goto } from "$app/navigation";
  import { number as echartsNumber } from "echarts";
  import { bindChart } from "../echart.js";
  import { padId } from "../data.js";
  import { theme } from "../theme.js";

  let { composites, xLabel = "x", yLabel = "y" } = $props();
  let node;
  let chart = $state(null);

  $effect(() => {
    if (!node) return;
    chart = bindChart(node);
    return () => { chart.dispose(); chart = null; };
  });

  $effect(() => {
    if (!chart || !composites) return;
    const t = theme();
    const data = composites.map((c) => ({
      value: [c.x, c.y, c.nnz, c.id, c.density, c.eff_rank, c.importance],
      name: String(c.id),
    }));
    // ECharts visualMap doesn't auto-derive bounds (VisualMapModel.js: "we do
    // not support the feature 'auto min/max'") — compute extent and round to
    // nice numbers via ECharts' own `nice()` (the helper its axes use).
    const nnz = composites.map((c) => c.nnz);
    const nnzMin = echartsNumber.nice(Math.min(...nnz), true);
    const nnzMax = echartsNumber.nice(Math.max(...nnz), false);
    // Importance is heavy-tailed; map sqrt to point-radius pixels for a fair
    // visual range. Smallest dot 4px, largest ~22px at the production AE.
    const impMax = Math.max(...composites.map((c) => c.importance));
    const symSize = (val) => 4 + 18 * Math.sqrt(val[6] / impMax);
    chart.set({
      backgroundColor: "transparent",
      animationDuration: 350,
      grid: { left: 72, right: 120, top: 40, bottom: 64, containLabel: false },
      tooltip: {
        backgroundColor: t.base200,
        borderColor: t.base300,
        textStyle: { color: t.baseContent, fontSize: 12 },
        padding: [8, 12],
        formatter: (p) =>
          `<b>composite ${p.value[3]}</b><br>` +
          `<span style="color:${t.muted}">density</span> ${p.value[4].toFixed(3)}<br>` +
          `<span style="color:${t.muted}">eff. rank</span> ${p.value[5].toFixed(2)}<br>` +
          `<span style="color:${t.muted}">nnz</span> ${p.value[2]}<br>` +
          `<span style="color:${t.muted}">importance</span> ${p.value[6].toExponential(2)}`,
      },
      xAxis: {
        type: "value", name: xLabel, nameLocation: "middle", nameGap: 36,
        splitNumber: 5,
        axisLabel: { fontSize: 11, color: t.faint },
        nameTextStyle: { fontSize: 12, color: t.muted },
        splitLine: { lineStyle: { color: t.base200 } },
        axisLine: { lineStyle: { color: t.base300 } },
        axisTick: { show: false },
      },
      yAxis: {
        type: "value", name: yLabel, nameLocation: "middle", nameGap: 50,
        splitNumber: 5,
        axisLabel: { fontSize: 11, color: t.faint },
        nameTextStyle: { fontSize: 12, color: t.muted },
        splitLine: { lineStyle: { color: t.base200 } },
        axisLine: { lineStyle: { color: t.base300 } },
        axisTick: { show: false },
      },
      visualMap: {
        type: "continuous", dimension: 2,
        min: nnzMin, max: nnzMax,
        right: 24, top: "center", calculable: true, orient: "vertical",
        textStyle: { fontSize: 11, color: t.muted },
        text: ["nnz", ""],
        inRange: { color: [t.warning, t.primary] },
      },
      series: [{
        type: "scatter",
        data,
        symbolSize: symSize,
        itemStyle: { opacity: 0.7 },
        emphasis: {
          focus: "self", scale: 1.6,
          itemStyle: { opacity: 1, borderColor: t.baseContent, borderWidth: 1 },
        },
        progressive: 1000,
      }],
    });
    chart.off("click");
    chart.on("click", (p) => goto(`${base}/composite/${padId(p.value[3])}`));
  });
</script>

<div bind:this={node} class="w-full h-full"></div>
