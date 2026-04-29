<script>
  import { page } from "$app/state";
  import Overview from "$lib/components/Overview.svelte";
  import CompositeList from "$lib/components/CompositeList.svelte";

  let { data } = $props();
  let index = $derived(data.index);
  let curated = $derived(data.curated?.picks ?? null);

  let view = $derived(page.url.searchParams.get("view") === "umap" ? "umap" : "scatter");

  let composites = $derived(index.ids.map((id) => {
    const c = {
      id,
      density: index.density[id], eff_rank: index.eff_rank[id],
      nnz: index.nnz[id], importance: index.importance[id],
    };
    if (view === "umap") [c.x, c.y] = index.umap_xy[id];
    else { c.x = c.density; c.y = c.eff_rank; }
    return c;
  }));

  let sidebar = $derived(curated ?? [...index.ids]
    .sort((a, b) => index.density[a] - index.density[b]).slice(0, 50)
    .map((id) => ({ id, label: index.density[id].toFixed(3) })));

  let summary = $derived.by(() => {
    const ids = index.ids, m = ids.length;
    const med = (f) => ids.map(f).sort((a, b) => a - b)[m >> 1];
    const maxImp = Math.max(...ids.map((id) => index.importance[id])) * m * 100;
    return [
      ["composites", m.toLocaleString()],
      ["density (median)", med((id) => index.density[id]).toFixed(3)],
      ["rank (median)", med((id) => index.eff_rank[id]).toFixed(2)],
      ["support (median)", med((id) => index.nnz[id]).toString()],
      ["importance · max", `${maxImp.toFixed(0)}%`],
    ];
  });

  const labels = { scatter: { x: "density", y: "rank" }, umap: { x: "UMAP-1", y: "UMAP-2" } };
</script>

<svelte:head><title>bae · overview</title></svelte:head>

<div class="grid grid-cols-[14rem_1fr_28rem] grid-rows-1 h-full divide-x divide-base-200">
  <CompositeList
    title={`${curated ? "curated" : "lowest density"} · top ${sidebar.length}`}
    items={sidebar} />

  <section class="p-6 min-h-0">
    <Overview {composites} xLabel={labels[view].x} yLabel={labels[view].y} />
  </section>

  <aside class="flex flex-col gap-3 px-6 py-6 overflow-hidden min-h-0">
    <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">model summary</h2>
    <dl class="flex flex-col gap-1.5 text-sm tabular-nums">
      {#each summary as [label, value]}
        <div class="flex items-baseline justify-between gap-3">
          <dt class="text-base-content/60">{label}</dt>
          <dd class="font-mono">{value}</dd>
        </div>
      {/each}
    </dl>
  </aside>
</div>
