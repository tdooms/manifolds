<script>
  import { base } from "$app/paths";
  import { padId } from "$lib/data.js";

  let { items } = $props();
</script>

<aside class="flex flex-col overflow-hidden min-h-0">
  <ul class="overflow-y-auto flex-1 min-h-0 flex flex-col divide-y divide-base-200">
    {#each items as c, i}
      <li class="[content-visibility:auto] [contain-intrinsic-size:auto_44px]">
        <a
          href="{base}/composite/{padId(c.id)}"
          data-sveltekit-preload-data="hover"
          class="group grid grid-cols-[1.75rem_1fr_auto] items-center gap-3 px-4 py-2.5 hover:bg-base-200/70 transition-colors duration-100">
          <span class="text-[11px] font-mono tabular-nums text-base-content/30 text-right group-hover:text-primary transition-colors">
            {i + 1}
          </span>
          <span class="text-sm leading-snug truncate
                       {c.label ? 'text-base-content/85 group-hover:text-base-content' : 'text-base-content/35 italic'}">
            {c.label ?? "[placeholder]"}
          </span>
          {#if c.value !== undefined}
            <span class="text-xs font-mono tabular-nums shrink-0
                         {c.value < 0 ? 'text-error/85' : 'text-base-content/55'}">
              {c.value >= 0 ? c.value.toFixed(3) : `−${(-c.value).toFixed(3)}`}
            </span>
          {/if}
        </a>
      </li>
    {/each}
  </ul>
</aside>
