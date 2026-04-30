<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME } from "$lib/data.js";

  let stats = $derived.by(() => {
    const m = page.data?.meta, idx = page.data?.index;
    if (!m || !idx) return null;
    const id = m.composite_id;
    const x = idx.importance[id] * idx.ids.length;                   // 1.0 = average composite
    const fmtX = x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x >= 0.01 ? x.toFixed(2) : x.toExponential(1);
    const sq = m.eigvals.map((v) => v * v).sort((a, b) => b - a);
    const total = sq.reduce((s, v) => s + v, 0);
    const captured = ((sq[0] + sq[1] + sq[2]) / total) * 100;
    return [
      ["density",    idx.density[id].toFixed(3),  "Hoyer of h(x) = xᵀBx · 0 = sparse, 1 = uniform"],
      ["rank",       idx.eff_rank[id].toFixed(2), "Effective rank · (Σ|λ|)² / Σλ²"],
      ["support",    String(idx.nnz[id]),          "# encoder features in down[k]"],
      ["importance", `${fmtX}×`,                   "× the average composite's mass · 1× = mean, 5× = five times the typical"],
      ["captured",   `${captured.toFixed(0)}%`,    "Top-3 eigvecs' share of ‖B‖²_F · how faithful the 3D scatter is"],
    ];
  });
</script>

<header class="flex items-center h-14 px-5 gap-5 border-b border-base-200 bg-base-100">
  <a
    href="{base}/"
    class="flex items-center justify-center w-9 h-9 rounded-md text-base-content/55 hover:text-base-content hover:bg-base-200 transition-colors shrink-0"
    aria-label="overview">
    <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>
      <polyline points="9 22 9 12 15 12 15 22"/>
    </svg>
  </a>

  <div class="flex items-baseline gap-2.5 min-w-0 text-xs font-mono text-base-content/45">
    <span class="tooltip tooltip-bottom cursor-help" data-tip="Model">{BASE}</span>
    <span class="text-base-content/20">/</span>
    <div class="tooltip tooltip-bottom cursor-help flex min-w-0" data-tip="Autoencoder">
      <span class="truncate">{NAME}</span>
    </div>
    {#if stats}
      <span class="text-base-content/20">/</span>
      <span class="tooltip tooltip-bottom cursor-help" data-tip="Composite">{page.params.id}</span>
    {/if}
  </div>

  {#if stats}
    <div class="ml-auto flex items-center gap-9 shrink-0 pr-1">
      {#each stats as [label, value, tip]}
        <div class="tooltip tooltip-bottom flex flex-col items-center cursor-help" data-tip={tip}>
          <span class="text-[10px] uppercase tracking-wider text-base-content/45 leading-none border-b border-dotted border-base-content/15 pb-px">
            {label}
          </span>
          <span class="text-sm font-mono tabular-nums text-base-content mt-1.5">{value}</span>
        </div>
      {/each}
    </div>
  {/if}
</header>
