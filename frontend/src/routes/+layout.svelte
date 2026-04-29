<script>
  import "../styles/global.css";
  import { onNavigate } from "$app/navigation";
  import InfoBar from "$lib/components/InfoBar.svelte";

  let { children } = $props();

  // View Transitions API — cross-fade the document on landing ↔ composite.
  // Skip composite ↔ composite: that layout already persists the WebGL scene
  // and Manifold3D handles its own tween. Snapshotting the canvas every nav
  // causes a GPU→CPU readback that lag-spikes the main thread.
  onNavigate((navigation) => {
    if (!document.startViewTransition) return;
    const sameLayout = navigation.from?.url.pathname.startsWith("/composite/") &&
                       navigation.to?.url.pathname.startsWith("/composite/");
    if (sameLayout) return;
    return new Promise((resolve) => {
      document.startViewTransition(async () => {
        resolve();
        await navigation.complete;
      });
    });
  });
</script>

<InfoBar />
<main class="flex-1 min-h-0">
  {@render children()}
</main>
