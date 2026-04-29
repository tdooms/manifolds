<script>
  let { index } = $props();

  // Aggregate stats over the rendered slice. Importance values sum to 1 by
  // construction so mean importance is exactly 1/m — instead we report the
  // distribution headroom (max / median × uniform). Density and rank are
  // straight means.
  let m = $derived(index.ids.length);
  let densities = $derived(index.ids.map((id) => index.density[id]));
  let ranks = $derived(index.ids.map((id) => index.eff_rank[id]));
  let imps = $derived(index.ids.map((id) => index.importance[id] * m));
  let supports = $derived(index.ids.map((id) => index.nnz[id]));

  const mean = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length;
  const median = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    return s.length % 2 ? s[(s.length - 1) >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
  };

  let rows = $derived([
    ["composites", m.toLocaleString()],
    ["density (median)", median(densities).toFixed(3)],
    ["rank (median)", median(ranks).toFixed(2)],
    ["support (median)", median(supports).toFixed(0)],
    ["importance · max", `${(Math.max(...imps) * 100).toFixed(0)}%`],
  ]);
</script>

<div class="flex flex-col gap-3">
  <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">model summary</h2>
  <dl class="flex flex-col gap-1.5 text-sm tabular-nums">
    {#each rows as [label, value]}
      <div class="flex items-baseline justify-between gap-3">
        <dt class="text-base-content/60">{label}</dt>
        <dd class="font-mono">{value}</dd>
      </div>
    {/each}
  </dl>
</div>
