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

  <section class="bg-base-100">
    <ManifoldScene {points} />
  </section>

  <aside class="flex flex-col gap-6 px-6 py-6 overflow-hidden min-h-0">
    {@render children()}
  </aside>
</div>
