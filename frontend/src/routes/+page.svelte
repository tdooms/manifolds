<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import Overview from "$lib/components/Overview.svelte";
  import Stats from "$lib/components/Stats.svelte";
  import { padId } from "$lib/data.js";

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

  let sidebar = $derived(curated
    ? curated.map((p) => ({ id: p.id, label: p.label }))
    : index.ids.map((id) => ({ id, density: index.density[id] }))
        .sort((a, b) => a.density - b.density).slice(0, 50)
        .map((c) => ({ id: c.id, label: c.density.toFixed(3) })));

  const labels = {
    scatter: { x: "density", y: "rank" },
    umap: { x: "UMAP-1", y: "UMAP-2" },
  };
</script>

<svelte:head><title>bae · overview</title></svelte:head>

<div class="grid grid-cols-[14rem_1fr_28rem] grid-rows-1 h-full divide-x divide-base-200">
  <aside class="flex flex-col gap-2 px-4 py-3 overflow-hidden min-h-0">
    <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">
      {curated ? "curated · " : "lowest density · top "}{sidebar.length}
    </h2>
    <ul class="flex flex-col gap-0.5 font-mono text-sm overflow-y-auto flex-1 min-h-0">
      {#each sidebar as c}
        <li class="[content-visibility:auto] [contain-intrinsic-size:auto_28px]">
          <a
            href="{base}/composite/{padId(c.id)}"
            class="flex items-baseline justify-between gap-3 px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors">
            <span>{padId(c.id)}</span>
            <span class="text-xs text-base-content/50 truncate">{c.label}</span>
          </a>
        </li>
      {/each}
    </ul>
  </aside>

  <section class="p-6 min-h-0">
    <Overview {composites} xLabel={labels[view].x} yLabel={labels[view].y} />
  </section>

  <aside class="px-6 py-6 overflow-hidden min-h-0">
    <Stats {index} />
  </aside>
</div>
