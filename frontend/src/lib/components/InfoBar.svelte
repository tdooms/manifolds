<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME } from "$lib/data.js";

  let stats = $derived.by(() => {
    const m = page.data?.meta, idx = page.data?.index;
    if (!m || !idx) return null;
    const id = m.composite_id;
    const pct = idx.importance[id] * idx.ids.length * 100;
    const fmtPct = pct >= 100 ? `${pct.toFixed(0)}%` : pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`;
    // Manifold capture: top-3 eigvecs' share of Frobenius energy = share of
    // Var[xᵀBx] under x~N(0,I) (Wick). Tells you how faithful the 3D scatter is.
    const sq = m.eigvals.map((v) => v * v).sort((a, b) => b - a);
    const total = sq.reduce((s, v) => s + v, 0);
    const captured = ((sq[0] + sq[1] + sq[2]) / total) * 100;
    return [
      ["density",    idx.density[id].toFixed(3),  "Hoyer of h(x) = xᵀBx · 0 = sparse, 1 = uniform"],
      ["rank",       idx.eff_rank[id].toFixed(2), "Effective rank · (Σ|λ|)² / Σλ²"],
      ["support",    String(idx.nnz[id]),          "Encoder features composing down[k]"],
      ["importance", fmtPct,                       "Wick self-Gram tr(B)² + 2‖B‖²_F · 100% = mean"],
      ["captured",   `${captured.toFixed(0)}%`,    "Top-3 eigvecs' share of ‖B‖²_F = share of Var[xᵀBx] explained by the 3D scatter"],
    ];
  });
</script>

<header class="flex items-center h-14 px-6 gap-6 border-b border-base-200 bg-base-100">
  <a href="{base}/" class="text-base font-semibold tracking-tight shrink-0 hover:opacity-70 transition-opacity">
    <span class="text-primary">b</span>ae
  </a>

  <div class="flex items-baseline gap-2.5 min-w-0 text-xs font-mono text-base-content/45">
    <span>{BASE}</span>
    <span class="text-base-content/20">/</span>
    <span class="truncate">{NAME}</span>
    {#if stats}
      <span class="text-base-content/20">/</span>
      <span>{page.params.id}</span>
    {/if}
  </div>

  {#if stats}
    <div class="ml-auto flex items-center gap-7 shrink-0">
      {#each stats as [label, value, tip]}
        <div class="tooltip tooltip-bottom flex flex-col items-start cursor-default" data-tip={tip}>
          <span class="text-[10px] uppercase tracking-wider text-base-content/40 leading-none">{label}</span>
          <span class="text-sm font-mono tabular-nums text-base-content mt-1">{value}</span>
        </div>
      {/each}
    </div>
  {/if}
</header>
