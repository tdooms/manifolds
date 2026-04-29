<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  let { title, items, descriptionOnly = false } = $props();
</script>

<aside class="flex flex-col overflow-hidden min-h-0">
  <div class="px-5 pt-4 pb-3 shrink-0">
    <h2 class="text-[11px] uppercase tracking-wider font-medium text-base-content/40">
      {title}
    </h2>
  </div>
  <ul class="overflow-y-auto flex-1 min-h-0 flex flex-col">
    {#each items as c, i}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_44px]">
        <a
          href="{base}/composite/{padId(c.id)}"
          class="group flex items-center gap-3 pl-4 pr-3 py-2.5 hover:bg-base-200 transition-colors duration-100">
          <span class="text-[11px] font-mono tabular-nums text-base-content/25 w-6 text-right shrink-0 group-hover:text-primary transition-colors">
            {i + 1}
          </span>
          {#if descriptionOnly}
            <span class="flex-1 text-sm leading-snug text-base-content/80 group-hover:text-base-content min-w-0">
              {c.label}
            </span>
          {:else}
            <span class="text-sm font-mono text-base-content/90">{padId(c.id)}</span>
            <span class="ml-auto text-xs text-base-content/45 tabular-nums">{c.label}</span>
          {/if}
          <svg
            class="w-3.5 h-3.5 shrink-0 text-base-content/0 group-hover:text-base-content/35 transition-colors"
            xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
            stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"
            aria-hidden="true">
            <path d="m9 18 6-6-6-6"/>
          </svg>
        </a>
      </li>
    {/each}
  </ul>
</aside>
