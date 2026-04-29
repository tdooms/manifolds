<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  // Unified row shape: { id, label?, value }. Same component for curated picks
  // (value = "?") and for nearest-by-similarity (value = cosine).
  let { title, items } = $props();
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
          data-sveltekit-preload-data="hover"
          class="group flex items-center gap-3 pl-4 pr-3 py-2.5 hover:bg-base-200 transition-colors duration-100">
          <span class="text-[11px] font-mono tabular-nums text-base-content/25 w-5 text-right shrink-0 group-hover:text-primary transition-colors">
            {i + 1}
          </span>
          <span class="text-xs font-mono tabular-nums text-base-content/70 shrink-0">{padId(c.id)}</span>
          <span class="flex-1 text-sm leading-snug min-w-0 truncate
                       {c.label ? 'text-base-content/80 group-hover:text-base-content' : 'text-base-content/30 italic'}">
            {c.label ?? "[placeholder]"}
          </span>
          <span class="text-xs font-mono tabular-nums text-base-content/45 shrink-0">{c.value}</span>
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
