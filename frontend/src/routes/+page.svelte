<script>
  import { base } from "$app/paths";
  import Overview from "$lib/components/Overview.svelte";
  import { BASE, NAME, padId } from "$lib/data.js";

  let { data } = $props();
  let index = $derived(data.index);

  // Overview can be plotted in three coordinate systems. Density × eff_rank is
  // the "natural" view; UMAP / PCA pull cluster structure out of the bilinear
  // forms (when there is any — most composites are near-orthogonal).
  let view = $state("scatter");

  let composites = $derived(index.ids.map((id) => {
    const c = { id, density: index.density[id], eff_rank: index.eff_rank[id], nnz: index.nnz[id] };
    if (view === "umap") [c.x, c.y] = index.umap_xy[id];
    else if (view === "pca") [c.x, c.y] = index.pca_xy[id];
    else { c.x = c.density; c.y = c.eff_rank; }
    return c;
  }));

  // Top-50 most selective. The full list is too long to skim and the scatter
  // already lets you click any dot — sidebar is for "where do I start?".
  let sorted = $derived(index.ids.map((id) => ({ id, density: index.density[id] }))
    .sort((a, b) => a.density - b.density).slice(0, 50));

  const labels = {
    scatter: { x: "density", y: "effective rank" },
    umap: { x: "UMAP-1", y: "UMAP-2" },
    pca: { x: "PCA-1", y: "PCA-2" },
  };
</script>

<svelte:head><title>bae · overview</title></svelte:head>

<div class="grid grid-cols-[1fr_26rem] grid-rows-1 h-full divide-x divide-base-200">
  <section class="flex flex-col p-8 gap-4 min-h-0">
    <header class="flex flex-col gap-2">
      <div class="flex items-end justify-between gap-4 flex-wrap">
        <h1 class="text-2xl">composite landscape</h1>
        <div role="group" class="join">
          {#each ["scatter", "umap", "pca"] as v}
            <button
              type="button"
              onclick={() => (view = v)}
              class="join-item btn btn-sm normal-case font-normal {view === v ? 'btn-primary' : 'btn-ghost'}">
              {v}
            </button>
          {/each}
        </div>
      </div>
      <p class="text-sm text-base-content/60 max-w-2xl leading-relaxed">
        One dot per live composite. <span class="text-base-content/80">{labels[view].x}</span> on x,
        <span class="text-base-content/80">{labels[view].y}</span> on y,
        <span class="text-base-content/80">nnz</span> as colour. Click to dive in.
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
      <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">most selective · top {sorted.length}</h2>
      <ul class="flex flex-col gap-0.5 font-mono text-sm overflow-y-auto flex-1 min-h-0">
        {#each sorted as c}
          <li class="[content-visibility:auto] [contain-intrinsic-size:auto_28px]">
            <a
              href="{base}/composite/{padId(c.id)}"
              class="flex items-baseline justify-between px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors">
              <span>{padId(c.id)}</span>
              <span class="text-xs text-base-content/50 tabular-nums">{c.density.toFixed(3)}</span>
            </a>
          </li>
        {/each}
      </ul>
    </div>
  </aside>
</div>
