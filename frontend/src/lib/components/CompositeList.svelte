<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  // descriptionOnly: when items carry human labels, the composite ID is noise
  // (it's still in the URL when you click). Show the label as the primary
  // navigation token and let it wrap.
  let { title, items, descriptionOnly = false } = $props();
</script>

<aside class="flex flex-col gap-2 px-4 py-3 overflow-hidden min-h-0">
  <h2 class="text-[11px] uppercase tracking-wider text-base-content/40">{title}</h2>
  <ul class="flex flex-col gap-0.5 overflow-y-auto flex-1 min-h-0">
    {#each items as c}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_28px]">
        <a
          href="{base}/composite/{padId(c.id)}"
          class="block px-3 py-1.5 rounded-md hover:bg-base-200 transition-colors text-sm leading-snug">
          {#if descriptionOnly}
            {c.label}
          {:else}
            <span class="font-mono">{padId(c.id)}</span>
            <span class="text-xs text-base-content/50 ml-3 tabular-nums">{c.label}</span>
          {/if}
        </a>
      </li>
    {/each}
  </ul>
</aside>
