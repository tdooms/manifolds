<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  let { title, items, descriptionOnly = false } = $props();
</script>

<aside class="flex flex-col overflow-hidden min-h-0">
  <h2 class="text-[11px] uppercase tracking-wider font-medium text-base-content/45 px-4 py-3 shrink-0">
    {title}
  </h2>
  <ul class="overflow-y-auto flex-1 min-h-0 divide-y divide-base-200">
    {#each items as c, i}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_42px]">
        <a
          href="{base}/composite/{padId(c.id)}"
          class="flex items-center gap-3 px-4 py-2.5 hover:bg-base-200/70 transition-colors duration-100 group">
          <span class="text-[11px] text-base-content/30 font-mono tabular-nums shrink-0 w-5 group-hover:text-base-content/50 transition-colors">
            {i + 1}
          </span>
          {#if descriptionOnly}
            <span class="text-sm leading-snug text-base-content/85 group-hover:text-base-content truncate">
              {c.label}
            </span>
          {:else}
            <span class="text-sm font-mono">{padId(c.id)}</span>
            <span class="ml-auto text-xs text-base-content/45 tabular-nums">{c.label}</span>
          {/if}
        </a>
      </li>
    {/each}
  </ul>
</aside>
