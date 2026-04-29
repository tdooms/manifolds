<script>
  // Top-N tokens by sampled intensity, with the ±4 context window. The reservoir
  // is weighted toward high |h|, so its top by intensity is a tight estimator of
  // the actual top-N from the full stream.
  let { points, top = 20 } = $props();

  let topRows = $derived.by(() => {
    const { intensity, contextCodes, contextStride: s, vocab } = points;
    const n = intensity.length;
    const idx = new Int32Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    const ranked = Array.from(idx).sort((a, b) => intensity[b] - intensity[a]).slice(0, top);
    const centre = s >> 1;
    return ranked.map((i) => {
      const tokens = new Array(s);
      for (let j = 0; j < s; j++) tokens[j] = vocab[contextCodes[i * s + j]];
      return { tokens, centre, intensity: intensity[i] };
    });
  });
</script>

<ul class="flex flex-col font-mono text-xs overflow-y-auto">
  {#each topRows as row}
    <li class="px-2 py-1 truncate hover:bg-base-200 rounded-sm">
      {#each row.tokens as t, i}<span
          class={i === row.centre
            ? "bg-primary/15 text-primary font-semibold rounded-sm px-0.5"
            : "text-base-content/40"}>{t}</span>{/each}
    </li>
  {/each}
</ul>
