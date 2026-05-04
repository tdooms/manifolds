<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME_DISPLAY } from "$lib/data.js";

  let stats = $derived.by(() => {
    const m = page.data?.meta, idx = page.data?.index;
    if (!m || !idx) return null;
    const id = m.composite_id;
    const x = idx.importance[id] * idx.ids.length;
    const fmtX = x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x >= 0.01 ? x.toFixed(2) : x.toExponential(1);
    const abs = m.eigvals.map(Math.abs).sort((a, b) => b - a);
    const total = abs.reduce((s, v) => s + v, 0);
    const captured = ((abs[0] + abs[1] + abs[2]) / total) * 100;
    return [
      {
        label: "density",
        value: idx.density[id].toFixed(3),
        formula: "(‖h‖₁/‖h‖₂ − 1) / (√n − 1)",
        blurb: "Hoyer density of the firing values across the cache. 0 = a single token fires, 1 = uniform across the corpus.",
      },
      {
        label: "rank",
        value: idx.eff_rank[id].toFixed(2),
        formula: "(Σ|λ|)² / Σλ²",
        blurb: "Effective rank of B — number of significant eigendirections, weighted by their magnitudes.",
      },
      {
        label: "support",
        value: String(idx.support[id]),
        formula: "‖down[k]‖₀",
        blurb: "Number of encoder features that combine to define this composite's bilinear form.",
      },
      {
        label: "importance",
        value: `${fmtX}×`,
        formula: "tr(B)² + 2‖B‖²_F",
        blurb: "Wick-corrected self-Gram, normalised so the average composite reads 1×. 5× = five times the typical mass.",
      },
      {
        label: "captured",
        value: `${captured.toFixed(0)}%`,
        formula: "(|λ₁| + |λ₂| + |λ₃|) / Σ|λ|",
        blurb: "Share of B's spectral mass (trace norm) carried by the three eigenvectors plotted as the 3D scatter — how much of the total signal that picture explains.",
      },
    ];
  });
</script>

<header class="grid grid-cols-[auto_1fr] items-center h-14 px-5 gap-5 border-b border-base-200 bg-base-100">
  <div class="flex items-center gap-3 min-w-0">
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
      <span>{BASE}</span>
      <span class="text-base-content/20">/</span>
      <div class="tooltip tooltip-bottom cursor-help flex min-w-0" data-tip="Autoencoder">
        <span class="truncate">{NAME_DISPLAY}</span>
      </div>
      {#if stats}
        <span class="text-base-content/20">/</span>
        <span class="tooltip tooltip-bottom cursor-help" data-tip="Composite">{page.params.id}</span>
      {/if}
    </div>
  </div>

  {#if stats}
    <div class="flex items-center justify-center gap-9">
      {#each stats as s}
        <div class="dropdown dropdown-hover dropdown-bottom dropdown-center cursor-help">
          <div tabindex="0" role="button" class="flex flex-col items-center">
            <span class="text-[10px] uppercase tracking-wider text-base-content/40 leading-none border-b border-dotted border-base-content/15 pb-px">
              {s.label}
            </span>
            <span class="text-sm font-mono tabular-nums text-base-content mt-1">{s.value}</span>
          </div>
          <div class="dropdown-content z-50 mt-3 w-72 card card-compact bg-base-100 shadow-xl border border-base-200">
            <div class="card-body !p-4 gap-2">
              <div class="flex items-baseline justify-between gap-2">
                <span class="text-xs uppercase tracking-wider text-base-content/50 font-semibold">{s.label}</span>
                <code class="text-xs font-mono text-primary tabular-nums">{s.value}</code>
              </div>
              <code class="block text-[11px] font-mono text-primary bg-primary/8 rounded px-2 py-1.5 leading-relaxed">{s.formula}</code>
              <p class="text-xs text-base-content/70 leading-relaxed">{s.blurb}</p>
            </div>
          </div>
        </div>
      {/each}
    </div>
  {/if}
</header>
