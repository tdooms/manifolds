<script>
  import { bindChart } from "../echart.js";
  import { theme } from "../theme.js";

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
    const t = theme();
    const centers = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);
    const niceX = (v) => {
      const n = Number(v), a = Math.abs(n);
      if (a < 1e-9) return "0";
      if (a >= 10) return n.toFixed(0);
      if (a >= 1) return n.toFixed(1);
      return n.toFixed(2);
    };
    const niceY = (v) => {
      if (v >= 1e6) return `${(v / 1e6).toFixed(0)}M`;
      if (v >= 1e3) return `${(v / 1e3).toFixed(0)}k`;
      return v.toFixed(0);
    };
    chart.set({
      backgroundColor: "transparent",
      animationDuration: 250,
      title: title
        ? { text: title, textStyle: { color: t.muted, fontSize: 12, fontWeight: "normal" } }
        : undefined,
      grid: { left: 56, right: 16, top: title ? 32 : 12, bottom: 28, containLabel: false },
      tooltip: {
        trigger: "axis",
        // `shadow` makes the entire column hoverable, including zero-count bins
        // whose bars vanish on a log axis. Standard pattern for bar charts.
        axisPointer: { type: "shadow" },
        backgroundColor: t.base200,
        borderColor: t.base300,
        textStyle: { color: t.baseContent, fontSize: 12 },
        formatter: (p) => {
          const i = p[0].dataIndex;
          return `<span style="color:${t.muted}">h ≈</span> ${niceX(centers[i])}<br>` +
                 `<span style="color:${t.muted}">count</span> ${counts[i]}`;
        },
      },
      xAxis: {
        // Value-axis lets ECharts pick round-number tick positions automatically.
        type: "value",
        splitNumber: 5,
        axisLabel: { fontSize: 11, color: t.faint, formatter: niceX },
        axisLine: { lineStyle: { color: t.base300 } },
        axisTick: { show: false },
        splitLine: { show: false },
      },
      yAxis: {
        type: "log",
        logBase: 10,
        min: 1,
        axisLabel: { fontSize: 11, color: t.faint, formatter: niceY },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: t.base200 } },
      },
      series: [{
        type: "bar",
        // ECharts auto-fits bar width on a value axis to the smallest x-spacing,
        // i.e. one bin. Removing `large` mode + zero-border makes them touch.
        data: counts.map((c, i) => ({
          value: [centers[i], Math.max(1, c)],
          itemStyle: { color: centers[i] >= 0 ? t.primary : t.error, borderWidth: 0 },
        })),
        barWidth: "100%",
      }],
    });
  });
</script>

<div bind:this={node} class="w-full h-full"></div>
