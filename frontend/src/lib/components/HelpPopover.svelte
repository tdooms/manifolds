<script>
  // `<details>` is the cheapest popover — no Svelte state, closes on outside
  // click via `<details closes-when-clicked-outside>` polyfill not needed
  // because we use a small button + summary that toggles open. Keep it dumb.
  let { children, label = "?" } = $props();
</script>

<details class="dropdown dropdown-end">
  <summary class="btn btn-ghost btn-xs btn-circle text-base-content/50 hover:text-base-content">{label}</summary>
  <div class="dropdown-content z-20 mt-2 w-80 p-4 bg-base-100 border border-base-200 rounded-lg shadow-lg text-xs leading-relaxed text-base-content/80">
    {@render children()}
  </div>
</details>
