<script>
  import Manifold3D from "./Manifold3D.svelte";
  import { dataUrl } from "../data.js";
  import { loadFeather, dequantize } from "../feather.js";

  // Lives in /composite/+layout.svelte → stays mounted across composite navigations.
  // When `paddedId` changes via $page.data, re-fetch and Manifold3D's tween branch
  // morphs source → target. `meta` and `vocab` come from the route data.
  let { paddedId, meta, vocab } = $props();
  let points = $state(null);
  let active = null;

  $effect(() => {
    const id = paddedId;
    if (id === active) return;
    active = id;
    loadFeather(dataUrl(`composite_${id}.feather`)).then((feather) => {
      if (id === active) points = dequantize(feather, meta, vocab);
    });
  });
</script>

{#if !points}
  <div class="flex items-center justify-center h-full text-base-content/50">
    <span class="loading loading-spinner loading-md"></span>
  </div>
{:else}
  <Manifold3D {points} />
{/if}
