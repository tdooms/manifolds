<script>
  import { page } from "$app/state";
  import { base } from "$app/paths";
  import ManifoldScene from "$lib/components/ManifoldScene.svelte";
  import { BASE, NAME, padId } from "$lib/data.js";

  let { children } = $props();

  let meta = $derived(page.data.meta);
  let points = $derived(page.data.points);
  let neighbours = $derived(meta?.neighbours_top20 ?? []);
</script>

<div class="grid grid-cols-[15rem_1fr_32rem] grid-rows-1 h-full divide-x divide-base-200">
  <aside class="flex flex-col p-5 overflow-hidden gap-4 min-h-0">
    <div class="flex flex-col gap-1">
      <span class="text-[11px] uppercase tracking-wider text-base-content/40">model</span>
      <span class="font-mono text-sm leading-tight">{BASE}</span>
      <span class="text-[11px] uppercase tracking-wider text-base-content/40 mt-1">autoencoder</span>
      <span class="font-mono text-xs text-base-content/70 leading-tight break-all">{NAME}</span>
    </div>
    <div class="flex flex-col gap-2 flex-1 min-h-0">
      <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">
        nearest 20 · similarity
      </h2>
      <ul class="flex flex-col gap-0.5 font-mono text-sm overflow-y-auto flex-1 min-h-0">
        {#each neighbours as [nid, cos]}
          {@const padded = padId(nid)}
          <li>
            <a
              href="{base}/composite/{padded}"
              class="flex items-baseline justify-between px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors text-base-content">
              <span>{padded}</span>
              <span class="text-xs tabular-nums text-base-content/50">{cos.toFixed(3)}</span>
            </a>
          </li>
        {/each}
      </ul>
    </div>
  </aside>

  <section class="relative bg-base-100">
    <ManifoldScene {points} />
    <p class="absolute bottom-3 left-3 max-w-[26rem] text-[11px] leading-relaxed text-base-content/40 pointer-events-none">
      Reservoir-weighted by (‖feats‖+ε)⁴ (Efraimidis–Spirakis A-ES). Points away
      from the origin are over-represented vs. their natural frequency, so the
      cloud reads denser at the tails than uniform sampling would show.
    </p>
  </section>

  <aside class="flex flex-col p-8 overflow-hidden gap-7 min-h-0">
    {@render children()}
  </aside>
</div>
