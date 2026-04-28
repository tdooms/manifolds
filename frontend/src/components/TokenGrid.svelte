<script>
  let { entries } = $props();
</script>

<div class="overflow-y-auto h-full text-xs font-mono">
  <ol class="space-y-0.5 p-2">
    {#each entries as entry, i}
      <li class="flex items-baseline gap-2 px-1 py-0.5 rounded hover:bg-base-200">
        <span class="text-base-content/40 w-6 text-right tabular-nums">{i + 1}</span>
        <span class="text-blue-600 w-14 tabular-nums">{entry.intensity.toFixed(3)}</span>
        <span class="flex-1 truncate">
          {#each entry.context as tok, j}<span
              class={j === entry.center
                ? "bg-blue-600 text-white px-0.5 rounded"
                : "text-base-content/70"}>{tok}</span>{/each}
        </span>
      </li>
    {/each}
  </ol>
</div>
