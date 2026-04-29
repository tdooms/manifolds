<script>
  import { base } from "$app/paths";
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

  let sidebar = $derived(curated
    ? curated.map((p) => ({ id: p.id, label: p.label, value: "?" }))
    : [...index.ids]
        .sort((a, b) => index.density[a] - index.density[b]).slice(0, 50)
        .map((id) => ({ id, label: null, value: index.density[id].toFixed(3) })));

  const labels = { scatter: { x: "density", y: "rank" }, umap: { x: "UMAP-1", y: "UMAP-2" } };
</script>

<svelte:head><title>bae · overview</title></svelte:head>

<div class="grid grid-cols-[20rem_1fr] grid-rows-1 h-full divide-x divide-base-200">
  <CompositeList
    title={`${curated ? "curated" : "lowest density"} · top ${sidebar.length}`}
    items={sidebar} />

  <section class="flex flex-col gap-4 p-6 min-h-0">
    <div role="tablist" class="tabs tabs-box self-center">
      {#each ["scatter", "umap"] as v}
        <a
          role="tab"
          href="{base}/{v === 'scatter' ? '' : `?view=${v}`}"
          class="tab text-base px-6 {view === v ? 'tab-active' : ''}">{v}</a>
      {/each}
    </div>
    <div class="flex-1 min-h-0">
      <Overview {composites} xLabel={labels[view].x} yLabel={labels[view].y} />
    </div>
  </section>
</div>
