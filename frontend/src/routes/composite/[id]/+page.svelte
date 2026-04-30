<script>
  import { page } from "$app/state";
  import Histogram from "$lib/components/Histogram.svelte";
  import Spectrum from "$lib/components/Spectrum.svelte";
  import TopActivations from "$lib/components/TopActivations.svelte";

  let { data } = $props();
  let meta = $derived(data.meta);
  let points = $derived(data.points);

  // `meta.eigvals` is the full spectrum (d=1024) in eigh-ascending order;
  // take top-32 by |λ| then sort ascending for symmetric display.
  let spectrum = $derived.by(() => {
    const ev = [...meta.eigvals];
    ev.sort((a, b) => Math.abs(b) - Math.abs(a));
    return ev.slice(0, 32).sort((a, b) => a - b);
  });
</script>

<svelte:head><title>bae · composite {page.params.id}</title></svelte:head>

<section class="flex flex-col gap-2">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">firing distribution</h3>
  <div class="h-36"><Histogram counts={meta.histogram.counts} edges={meta.histogram.edges} /></div>
</section>

<section class="flex flex-col gap-2">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">eigenvalue spectrum · top 32</h3>
  <div class="h-36"><Spectrum values={spectrum} /></div>
</section>

<section class="flex flex-col gap-2 flex-1 min-h-0">
  <h3 class="text-[11px] uppercase tracking-wider text-base-content/40">
    top activations <span class="text-base-content/30 normal-case tracking-normal">(relative)</span>
  </h3>
  <div class="flex-1 min-h-0 overflow-hidden"><TopActivations {points} top={6} /></div>
</section>
