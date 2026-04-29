<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  // descriptionOnly: when items carry human labels, the composite ID is noise
  // (it's still in the URL when you click). Show the label as the primary
  // navigation token and let it wrap.
  let { title, items, descriptionOnly = false } = $props();
</script>

<aside class="flex flex-col gap-3 px-3 py-4 overflow-hidden min-h-0">
  <h2 class="text-[11px] uppercase tracking-wider text-base-content/40 px-2">{title}</h2>
  <ul class="menu menu-sm w-full p-0 gap-0.5 overflow-y-auto flex-1 min-h-0 flex-nowrap">
    {#each items as c}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_36px]">
        <a href="{base}/composite/{padId(c.id)}" class="rounded-md leading-snug">
          {#if descriptionOnly}
            <span class="grow truncate">{c.label}</span>
          {:else}
            <span class="font-mono text-base-content">{padId(c.id)}</span>
            <span class="ml-auto text-xs text-base-content/50 tabular-nums">{c.label}</span>
          {/if}
        </a>
      </li>
    {/each}
  </ul>
</aside>
