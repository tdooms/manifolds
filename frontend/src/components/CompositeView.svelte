<script>
  import Manifold3D from "./Manifold3D.svelte";
  import { dataUrl } from "../lib/data.js";
  import { loadFeather, dequantize } from "../lib/feather.js";

  let { paddedId, meta } = $props();
  let points = $state(null);
  let error = $state(null);

  $effect(() => {
    let cancelled = false;
    loadFeather(dataUrl(`composite_${paddedId}.feather`))
      .then((feather) => { if (!cancelled) points = dequantize(feather, meta); })
      .catch((e) => { if (!cancelled) error = String(e); });
    return () => { cancelled = true; };
  });
</script>

{#if error}
  <div class="flex items-center justify-center h-full text-error font-mono text-sm">{error}</div>
{:else if !points}
  <div class="flex items-center justify-center h-full text-base-content/50">
    <span class="loading loading-spinner loading-md"></span>
  </div>
{:else}
  <Manifold3D {points} />
{/if}
