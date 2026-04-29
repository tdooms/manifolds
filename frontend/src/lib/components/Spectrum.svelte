<script>
  import { bindChart } from "../echart.js";
  import { theme } from "../theme.js";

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
    const t = theme();
    chart.set({
      backgroundColor: "transparent",
      animationDuration: 250,
      title: title
        ? { text: title, textStyle: { color: t.muted, fontSize: 12, fontWeight: "normal" } }
        : undefined,
      grid: { left: 48, right: 16, top: title ? 32 : 12, bottom: 24, containLabel: false },
      tooltip: {
        trigger: "axis",
        backgroundColor: t.base200,
        borderColor: t.base300,
        textStyle: { color: t.baseContent, fontSize: 12 },
        formatter: (p) => `λ<sub>${p[0].dataIndex}</sub> = ${p[0].value.toFixed(4)}`,
      },
      xAxis: { type: "category", show: false, data: values.map((_, i) => i) },
      yAxis: {
        type: "value",
        // Symmetric range so the zero line sits in the middle and positive /
        // negative bars get equal visual weight. ECharts accepts min/max as
        // functions over the data extent.
        min: ({ min, max }) => -Math.max(Math.abs(min), Math.abs(max)),
        max: ({ min, max }) =>  Math.max(Math.abs(min), Math.abs(max)),
        splitNumber: 4,
        axisLabel: {
          fontSize: 11, color: t.faint,
          formatter: (v) => {
            if (v === 0) return "0";
            const a = Math.abs(v);
            if (a >= 1) return v.toFixed(1);
            if (a >= 0.01) return v.toFixed(2);
            return v.toExponential(1);
          },
        },
        splitLine: { lineStyle: { color: t.base200 } },
      },
      series: [{
        type: "bar",
        data: values.map((v) => ({ value: v, itemStyle: { color: v >= 0 ? t.primary : t.error } })),
        barWidth: "85%",
      }],
    });
  });
</script>

<div bind:this={node} class="w-full h-full"></div>
