<script>
  import { page } from "$app/state";
  import Histogram from "$lib/components/Histogram.svelte";
  import Spectrum from "$lib/components/Spectrum.svelte";
  import TopActivations from "$lib/components/TopActivations.svelte";

  let { data } = $props();
  let meta = $derived(data.meta);
  let points = $derived(data.points);
  let index = $derived(page.data.index);

  let spectrum = $derived([...meta.eigvals_top].sort((a, b) => a - b));
  let support = $derived(index.nnz[meta.composite_id]);
  let density = $derived(index.density[meta.composite_id]);
  let rank = $derived(index.eff_rank[meta.composite_id]);
  let importance = $derived(index.importance[meta.composite_id] * index.ids.length);
</script>

<svelte:head><title>bae · composite {page.params.id}</title></svelte:head>

<header class="flex flex-wrap items-baseline gap-x-4 gap-y-1 pb-1">
  <span class="text-[11px] uppercase tracking-wider text-base-content/40">composite</span>
  <h1 class="font-mono text-xl tabular-nums">{page.params.id}</h1>
  <div class="flex flex-wrap gap-x-4 text-sm text-base-content/70 tabular-nums ml-auto">
    <span>density <span class="text-base-content">{density.toFixed(3)}</span></span>
    <span>rank <span class="text-base-content">{rank.toFixed(2)}</span></span>
    <span>support <span class="text-base-content">{support}</span></span>
    <span>importance <span class="text-base-content">{importance >= 1 ? importance.toFixed(2) : importance.toFixed(3)}× uniform</span></span>
  </div>
</header>

<section class="flex flex-col gap-2">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">eigenvalue spectrum · top 32</h3>
  <div class="h-36"><Spectrum values={spectrum} /></div>
</section>

<section class="flex flex-col gap-2">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">firing distribution · h = xᵀBx</h3>
  <div class="h-36"><Histogram counts={meta.histogram.counts} edges={meta.histogram.edges} /></div>
</section>

<section class="flex flex-col gap-2 flex-1 min-h-0">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">top activations</h3>
  <div class="flex-1 min-h-0 overflow-hidden"><TopActivations {points} top={20} /></div>
</section>
