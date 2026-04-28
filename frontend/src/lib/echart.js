import * as echarts from "echarts";

/**
 * Bind an echarts canvas instance to a DOM node, returning `{set, on, dispose}`.
 * Resizes follow the node via ResizeObserver. Caller drives data via `set(option)`.
 */
export function bindChart(node) {
  const chart = echarts.init(node);
  const ro = new ResizeObserver(() => chart.resize());
  ro.observe(node);
  return {
    set: (option) => chart.setOption(option, true),
    on: (event, fn) => chart.on(event, fn),
    off: (event) => chart.off(event),
    dispose: () => { ro.disconnect(); chart.dispose(); },
  };
}
