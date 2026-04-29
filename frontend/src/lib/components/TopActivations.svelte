<script>
  // Top-N tokens by sampled |firing|, with the ±4 context window. Sign of h
  // tints the central token: positive firings render in primary, negative in
  // error — matches the diverging colormap on the 3D scatter.
  let { points, top = 20 } = $props();

  let topRows = $derived.by(() => {
    const { signed, contextCodes, contextStride: s, vocab } = points;
    const n = signed.length;
    const idx = Array.from({ length: n }, (_, i) => i)
      .sort((a, b) => Math.abs(signed[b]) - Math.abs(signed[a]))
      .slice(0, top);
    const centre = s >> 1;
    return idx.map((i) => {
      const tokens = new Array(s);
      for (let j = 0; j < s; j++) tokens[j] = vocab[contextCodes[i * s + j]];
      return { tokens, centre, sign: Math.sign(signed[i]) };
    });
  });
</script>

<ul class="flex flex-col font-mono text-xs overflow-y-auto">
  {#each topRows as row}
    <li class="px-2 py-1 truncate hover:bg-base-200 rounded-sm">
      {#each row.tokens as t, i}<span
          class={i === row.centre
            ? row.sign >= 0
              ? "bg-primary/15 text-primary font-semibold rounded-sm px-0.5"
              : "bg-error/15 text-error font-semibold rounded-sm px-0.5"
            : "text-base-content/40"}>{t}</span>{/each}
    </li>
  {/each}
</ul>
