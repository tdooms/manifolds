<script>
  import { onMount } from "svelte";
  import Manifold3D from "./Manifold3D.svelte";
  import { dataUrl } from "../lib/data.js";
  import { loadFeather, dequantize } from "../lib/feather.js";

  // URL-driven self-loader: persisted across `transition:persist`-tagged navigations
  // so click-to-different-composite tweens in place rather than hard-cuts via remount.
  const ID_RE = /composite\/(\d{5})/;
  let points = $state(null);
  let active = null;

  async function load(paddedId) {
    if (paddedId === active) return;
    active = paddedId;
    const [feather, meta] = await Promise.all([
      loadFeather(dataUrl(`composite_${paddedId}.feather`)),
      fetch(dataUrl(`composite_${paddedId}.json`)).then((r) => r.json()),
    ]);
    if (paddedId !== active) return;                                    // raced past us
    points = dequantize(feather, meta);
  }

  function sync() {
    const m = location.pathname.match(ID_RE);
    if (m) load(m[1]);
  }

  onMount(() => {
    sync();
    document.addEventListener("astro:after-swap", sync);
    return () => document.removeEventListener("astro:after-swap", sync);
  });
</script>

{#if !points}
  <div class="flex items-center justify-center h-full text-base-content/50">
    <span class="loading loading-spinner loading-md"></span>
  </div>
{:else}
  <Manifold3D {points} />
{/if}
