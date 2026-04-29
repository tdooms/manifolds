<script>
  // Two stacks: top-N firing positive (primary) and top-N firing negative
  // (error). Mirrors the diverging colormap on the 3D scatter — color-mix in
  // srgb-linear matches the shader's linear-RGB interpolation toward the
  // base-300 neutral, so low |h| values fade to gray exactly like the dots.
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

    const maxAbs = Math.max(
      ...positive.map((i) => signed[i]),
      ...negative.map((i) => -signed[i]),
      1e-12,
    );

    const row = (i) => {
      const tokens = new Array(s);
      for (let j = 0; j < s; j++) tokens[j] = vocab[contextCodes[i * s + j]];
      return { tokens, centre, value: signed[i], intensity: Math.abs(signed[i]) / maxAbs };
    };
    return { positive: positive.map(row), negative: negative.map(row) };
  });

  const fmt = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  const mix = (tone, intensity) =>
    `color-mix(in srgb-linear, var(--color-${tone}) ${Math.round(intensity * 100)}%, var(--color-base-300))`;
</script>

<div class="flex flex-col gap-4 overflow-y-auto">
  {#each [["Top positive", split.positive, "primary"], ["Top negative", split.negative, "error"]] as [label, rows, tone]}
    {#if rows.length}
      <section class="flex flex-col">
        <h4 class="text-xs font-semibold uppercase tracking-wide mb-1.5">
          <span class={tone === "primary" ? "text-primary" : "text-error"}>{label}</span>
          <span class="text-base-content/45 font-normal text-[10px] ml-1">· top {rows.length}</span>
        </h4>
        <ul class="flex flex-col font-mono text-xs">
          {#each rows as row}
            <li class="py-1 truncate hover:bg-base-200 rounded-sm flex items-baseline gap-2">
              <span
                class="tabular-nums shrink-0 w-12 text-right font-semibold"
                style="color: {mix(tone, row.intensity)}"
              >{fmt(row.value)}</span>
              <span class="truncate flex-1">
                {#each row.tokens as t, i}<span
                    class={i === row.centre
                      ? tone === "primary"
                        ? "bg-primary/15 text-primary font-semibold rounded-sm px-0.5"
                        : "bg-error/15 text-error font-semibold rounded-sm px-0.5"
                      : "text-base-content/40"}
                  >{t}</span>{/each}
              </span>
            </li>
          {/each}
        </ul>
      </section>
    {/if}
  {/each}
</div>
