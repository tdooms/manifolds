<script>
  import { page } from "$app/state";
  import ManifoldScene from "$lib/components/ManifoldScene.svelte";
  import CompositeList from "$lib/components/CompositeList.svelte";

  let { children } = $props();

  let meta = $derived(page.data.meta);
  let points = $derived(page.data.points);
  let curatedById = $derived(Object.fromEntries(
    (page.data.curated?.picks ?? []).map((p) => [p.id, p.label])));
  // Subspace cosine is normally tight near zero (high-d, low-rank → near-orthogonal);
  // sqrt at display lifts the bottom of the range. Monotonic, doesn't reorder.
  let neighbours = $derived((meta?.neighbours_top20 ?? [])
    .map(([id, cos]) => ({
      id,
      label: curatedById[id] ?? null,
      value: (Math.sign(cos) * Math.sqrt(Math.abs(cos))).toFixed(3),
    })));
</script>

<div class="grid grid-cols-[20rem_1fr_28rem] grid-rows-1 h-full divide-x divide-base-200">
  <CompositeList title="nearest 20 · similarity" items={neighbours} />

  <section class="relative bg-base-100">
    <ManifoldScene {points} />
    <div
      class="tooltip tooltip-top absolute bottom-3 left-3"
      data-tip="Reservoir-weighted by (‖feats‖+ε)⁴ — points far from origin are over-represented vs. natural frequency.">
      <button class="btn btn-circle btn-sm bg-base-200 border-base-300 text-base-content/70 hover:bg-base-300 hover:text-base-content" aria-label="sampling info">?</button>
    </div>
  </section>

  <aside class="flex flex-col gap-6 px-6 py-6 overflow-hidden min-h-0">
    {@render children()}
  </aside>
</div>
