<script>
  import { page } from "$app/state";
  import { base } from "$app/paths";
  import ManifoldScene from "$lib/components/ManifoldScene.svelte";
  import HelpPopover from "$lib/components/HelpPopover.svelte";
  import { padId } from "$lib/data.js";

  let { children } = $props();

  let meta = $derived(page.data.meta);
  let points = $derived(page.data.points);
  let neighbours = $derived(meta?.neighbours_top20 ?? []);
</script>

<div class="grid grid-cols-[14rem_1fr_28rem] grid-rows-1 h-full divide-x divide-base-200">
  <aside class="flex flex-col gap-2 px-4 py-3 overflow-hidden min-h-0">
    <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">nearest 20 · similarity</h2>
    <ul class="flex flex-col gap-0.5 font-mono text-sm overflow-y-auto flex-1 min-h-0">
      {#each neighbours as [nid, cos]}
        {@const padded = padId(nid)}
        <li>
          <a
            href="{base}/composite/{padded}"
            class="flex items-baseline justify-between gap-3 px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors">
            <span>{padded}</span>
            <span class="text-xs tabular-nums text-base-content/50">{cos.toFixed(3)}</span>
          </a>
        </li>
      {/each}
    </ul>
  </aside>

  <section class="relative bg-base-100">
    <ManifoldScene {points} />
    <div class="absolute bottom-3 left-3">
      <HelpPopover label="?">
        <p class="font-medium text-base-content mb-2">how points are sampled</p>
        <p>
          Reservoir-weighted by <code>(‖feats‖+ε)⁴</code> (Efraimidis–Spirakis A-ES).
          Points away from the origin are over-represented vs. their natural
          frequency, so the cloud reads denser at the tails than uniform sampling
          would show.
        </p>
      </HelpPopover>
    </div>
  </section>

  <aside class="flex flex-col gap-6 px-6 py-6 overflow-hidden min-h-0">
    {@render children()}
  </aside>
</div>
