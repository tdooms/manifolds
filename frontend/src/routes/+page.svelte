<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import Overview from "$lib/components/Overview.svelte";
  import { BASE, NAME, padId } from "$lib/data.js";

  let { data } = $props();
  let index = $derived(data.index);
  let curated = $derived(data.curated?.picks ?? null);

  // View lives in the URL (`?view=umap`) so back/forward + bookmarks just work.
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

  // Sidebar prefers `curated.json` from `cli.curate` (Claude-picked, with
  // labels). Fallback when the curate step hasn't run: the 50 most-concentrated
  // composites by density — a no-extra-data starting point.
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

<div class="grid grid-cols-[1fr_26rem] grid-rows-1 h-full divide-x divide-base-200">
  <section class="flex flex-col p-8 gap-4 min-h-0">
    <header class="flex flex-col gap-2">
      <div class="flex items-end justify-between gap-4 flex-wrap">
        <h1 class="text-2xl">composite landscape</h1>
        <div role="group" class="join">
          {#each ["scatter", "umap"] as v}
            <a
              href="{base}/{v === 'scatter' ? '' : `?view=${v}`}"
              class="join-item btn btn-sm normal-case font-normal {view === v ? 'btn-primary' : 'btn-ghost'}">
              {v}
            </a>
          {/each}
        </div>
      </div>
      <p class="text-sm text-base-content/60 max-w-2xl leading-relaxed">
        One dot per live composite. <span class="text-base-content/80">{labels[view].x}</span> on x,
        <span class="text-base-content/80">{labels[view].y}</span> on y,
        <span class="text-base-content/80">support</span> as colour,
        <span class="text-base-content/80">importance</span> as size. Click to inspect.
      </p>
    </header>
    <div class="flex-1 min-h-0">
      <Overview {composites} xLabel={labels[view].x} yLabel={labels[view].y} />
    </div>
  </section>

  <aside class="flex flex-col p-6 gap-5 overflow-hidden min-h-0">
    <div class="flex flex-col gap-1">
      <span class="text-[11px] uppercase tracking-wider text-base-content/40">model</span>
      <span class="font-mono text-sm leading-tight">{BASE}</span>
      <span class="text-[11px] uppercase tracking-wider text-base-content/40 mt-2">autoencoder</span>
      <span class="font-mono text-xs text-base-content/70 leading-tight break-all">{NAME}</span>
    </div>

    <div class="flex flex-col gap-2 flex-1 min-h-0">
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
    </div>
  </aside>
</div>
