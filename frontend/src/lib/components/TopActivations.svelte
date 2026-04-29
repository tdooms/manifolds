<script>
  // Two stacks: top-N firing positive (primary) and top-N firing negative
  // (error). Mirrors the diverging colormap on the 3D scatter — cancellation
  // tokens never appear here because they aren't "top" in either direction.
  let { points, top = 6 } = $props();

  let split = $derived.by(() => {
    const { signed, contextCodes, contextStride: s, vocab } = points;
    const n = signed.length;
    const idx = Array.from({ length: n }, (_, i) => i);
    const positive = idx.filter((i) => signed[i] > 0)
      .sort((a, b) => signed[b] - signed[a]).slice(0, top);
    const negative = idx.filter((i) => signed[i] < 0)
      .sort((a, b) => signed[a] - signed[b]).slice(0, top);
    const centre = s >> 1;
    const row = (i) => {
      const tokens = new Array(s);
      for (let j = 0; j < s; j++) tokens[j] = vocab[contextCodes[i * s + j]];
      return { tokens, centre };
    };
    return { positive: positive.map(row), negative: negative.map(row) };
  });
</script>

<div class="flex flex-col gap-3 overflow-y-auto">
  {#each [["top positive", split.positive, "primary"], ["top negative", split.negative, "error"]] as [label, rows, tone]}
    {#if rows.length}
      <section class="flex flex-col">
        <h4 class="text-[10px] uppercase tracking-wider text-base-content/45 px-2 mb-1">
          {label} · {rows.length}
        </h4>
        <ul class="flex flex-col font-mono text-xs">
          {#each rows as row}
            <li class="px-2 py-1 truncate hover:bg-base-200 rounded-sm">
              {#each row.tokens as t, i}<span
                  class={i === row.centre
                    ? tone === "primary"
                      ? "bg-primary/15 text-primary font-semibold rounded-sm px-0.5"
                      : "bg-error/15 text-error font-semibold rounded-sm px-0.5"
                    : "text-base-content/40"}>{t}</span>{/each}
            </li>
          {/each}
        </ul>
      </section>
    {/if}
  {/each}
</div>
