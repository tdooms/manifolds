<script>
  import "../styles/global.css";
  import { onNavigate } from "$app/navigation";
  import InfoBar from "$lib/components/InfoBar.svelte";

  let { children } = $props();

  // View Transitions API — cross-fade the document on every client-side
  // navigation. No-op on browsers without support (still navigates instantly).
  onNavigate((navigation) => {
    if (!document.startViewTransition) return;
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
