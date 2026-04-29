<script>
  import "../styles/global.css";
  import InfoBar from "$lib/components/InfoBar.svelte";

  let { children } = $props();
</script>

<InfoBar />
<main class="flex-1 min-h-0">
  {@render children()}
</main>
