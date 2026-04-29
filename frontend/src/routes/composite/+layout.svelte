<script>
  import { page } from "$app/state";
  import ManifoldScene from "$lib/components/ManifoldScene.svelte";
  import CompositeList from "$lib/components/CompositeList.svelte";

  let { children } = $props();

  let meta = $derived(page.data.meta);
  let points = $derived(page.data.points);
  let neighbours = $derived((meta?.neighbours_top20 ?? [])
    .map(([id, cos]) => ({ id, label: cos.toFixed(3) })));
</script>

<div class="grid grid-cols-[14rem_1fr_28rem] grid-rows-1 h-full divide-x divide-base-200">
  <CompositeList title="nearest 20 · similarity" items={neighbours} />

  <section class="relative bg-base-100">
    <ManifoldScene {points} />
    <div
      class="tooltip tooltip-right tooltip-info absolute bottom-3 left-3"
      data-tip="Reservoir-weighted by (‖feats‖+ε)⁴ — points far from origin are over-represented vs. natural frequency.">
      <button class="btn btn-circle btn-xs btn-ghost text-base-content/30 hover:text-base-content/70" aria-label="sampling info">?</button>
    </div>
  </section>

  <aside class="flex flex-col gap-6 px-6 py-6 overflow-hidden min-h-0">
    {@render children()}
  </aside>
</div>
