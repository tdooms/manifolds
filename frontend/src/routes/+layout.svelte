<script>
  import "../styles/global.css";
  import { base } from "$app/paths";

  let { children } = $props();
</script>

<header class="navbar bg-base-100 border-b border-base-200 px-6 h-14 min-h-14">
  <a class="text-lg font-semibold tracking-tight" href="{base}/">
    <span class="text-primary">b</span>ae
  </a>
</header>
<main class="flex-1 min-h-0">
  {@render children()}
</main>
