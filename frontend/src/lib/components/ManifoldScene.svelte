<script>
  import Manifold3D from "./Manifold3D.svelte";

  // Lives in /composite/+layout.svelte → stays mounted across composite navigations.
  // `points` is loaded by /composite/[id]/+page.ts; updates trigger Manifold3D's
  // tween branch (source → target morph).
  let { points } = $props();
</script>

{#if !points}
  <div class="flex items-center justify-center h-full text-base-content/50">
    <span class="loading loading-spinner loading-md"></span>
  </div>
{:else}
  <Manifold3D {points} />
{/if}
