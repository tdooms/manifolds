<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  let { title, items } = $props();
</script>

<aside class="flex flex-col gap-2 px-4 py-3 overflow-hidden min-h-0">
  <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">{title}</h2>
  <ul class="flex flex-col gap-0.5 font-mono text-sm overflow-y-auto flex-1 min-h-0">
    {#each items as c}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_28px]">
        <a
          href="{base}/composite/{padId(c.id)}"
          class="flex items-baseline justify-between gap-3 px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors">
          <span>{padId(c.id)}</span>
          <span class="text-xs text-base-content/50 truncate tabular-nums">{c.label}</span>
        </a>
      </li>
    {/each}
  </ul>
</aside>
