<script>
  import Manifold3D from "./Manifold3D.svelte";
  import { dataUrl } from "../lib/data.js";
  import { loadFeather, loadContextBin, dequantize } from "../lib/feather.js";

  let { paddedId, meta } = $props();
  let points = $state(null);

  $effect(() => {
    let cancelled = false;
    Promise.all([
      loadFeather(dataUrl(`composite_${paddedId}.feather`)),
      loadContextBin(dataUrl(`composite_${paddedId}_ctx.bin`)),
    ]).then(([feather, ctx]) => {
      if (!cancelled) points = dequantize(feather, ctx, meta);
    });
    return () => { cancelled = true; };
  });
</script>

{#if !points}
  <div class="flex items-center justify-center h-full text-base-content/50">
    <span class="loading loading-spinner loading-md"></span>
  </div>
{:else}
  <Manifold3D {points} />
{/if}
