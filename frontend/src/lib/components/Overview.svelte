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
    // Normalise importance so a uniform composite contributes 1.0 (`× uniform`
    // in the tooltip). Backend ships values that sum to 1 across composites,
    // so multiplying by m gives mean = 1.
    const m = composites.length;
    // Tooltip reads value[4]/[5]/[6] etc. — keep the order in sync with the formatter below.
    const data = composites.map((c) => ({
      value: [c.x, c.y, c.support, c.id, c.density, c.eff_rank, c.importance * m],
      name: String(c.id),
    }));
    // ECharts visualMap doesn't auto-derive bounds (VisualMapModel.js: "we do
    // not support the feature 'auto min/max'") — compute extent and round to
    // nice numbers via ECharts' own `nice()` (the helper its axes use).
    const support = composites.map((c) => c.support);
    const supMin = echartsNumber.nice(Math.min(...support), true);
    const supMax = echartsNumber.nice(Math.max(...support), false);
    // Importance is heavy-tailed: sqrt compresses the long tail; modest
    // amplitude so dots stay readable rather than showy.
    const impMax = Math.max(...data.map((d) => d.value[6]));
    const symSize = (val) => 2.4 + 7.2 * Math.sqrt(val[6] / impMax);
    chart.set({
      backgroundColor: "transparent",
      animationDuration: 350,
      grid: { left: 72, right: 120, top: 40, bottom: 64, containLabel: false },
      tooltip: {
        backgroundColor: t.base200,
        borderColor: t.base300,
        textStyle: { color: t.baseContent, fontSize: 12 },
        padding: [8, 12],
        formatter: (p) => {
          const pct = p.value[6] * 100;
          const fmt = pct >= 100 ? pct.toFixed(0) : pct >= 1 ? pct.toFixed(1) : pct.toFixed(2);
          return `<b>composite ${p.value[3]}</b><br>` +
            `<span style="color:${t.muted}">density</span> ${p.value[4].toFixed(3)}<br>` +
            `<span style="color:${t.muted}">rank</span> ${p.value[5].toFixed(2)}<br>` +
            `<span style="color:${t.muted}">support</span> ${p.value[2]}<br>` +
            `<span style="color:${t.muted}">importance</span> ${fmt}%`;
        },
      },
      xAxis: {
        type: "value", name: xLabel, nameLocation: "middle", nameGap: 36,
        scale: true, splitNumber: 5,
        axisLabel: { fontSize: 11, color: t.faint },
        nameTextStyle: { fontSize: 12, color: t.muted },
        splitLine: { lineStyle: { color: t.base200 } },
        axisLine: { lineStyle: { color: t.base300 } },
        axisTick: { show: false },
      },
      yAxis: {
        type: "value", name: yLabel, nameLocation: "middle", nameGap: 50,
        scale: true, splitNumber: 5,
        axisLabel: { fontSize: 11, color: t.faint },
        nameTextStyle: { fontSize: 12, color: t.muted },
        splitLine: { lineStyle: { color: t.base200 } },
        axisLine: { lineStyle: { color: t.base300 } },
        axisTick: { show: false },
      },
      visualMap: {
        type: "continuous", dimension: 2,
        min: supMin, max: supMax,
        right: 24, top: "center", calculable: true, orient: "vertical",
        textStyle: { fontSize: 11, color: t.muted },
        text: ["support", ""],
        inRange: { color: [t.softPink, t.primary] },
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
