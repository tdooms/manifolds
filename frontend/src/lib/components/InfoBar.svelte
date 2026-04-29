<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME } from "$lib/data.js";

  let stats = $derived.by(() => {
    const m = page.data?.meta, idx = page.data?.index;
    if (!m || !idx) return null;
    const id = m.composite_id;
    const pct = idx.importance[id] * idx.ids.length * 100;
    return {
      density: idx.density[id].toFixed(3),
      rank: idx.eff_rank[id].toFixed(2),
      support: idx.nnz[id],
      importance: pct >= 100 ? `${pct.toFixed(0)}%` : pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`,
    };
  });

  const SEP = "›";
</script>

<header class="navbar bg-base-100 border-b border-base-200 px-6 min-h-14 h-14 gap-6">
  <a href="{base}/" class="text-base font-semibold tracking-tight hover:opacity-80 transition-opacity">
    <span class="text-primary">b</span>ae
  </a>

  <nav class="flex items-center gap-2 text-xs text-base-content/50">
    <span class="font-mono">{BASE}</span>
    <span class="text-base-content/30">{SEP}</span>
    <span class="font-mono truncate max-w-[26rem]">{NAME}</span>
    {#if stats}
      <span class="text-base-content/30">{SEP}</span>
      <span class="font-mono text-sm text-base-content/80">{page.params.id}</span>
    {/if}
  </nav>

  <div class="ml-auto flex items-center gap-3">
    {#if stats}
      <dl class="flex items-baseline gap-4 text-xs">
        {#each Object.entries(stats) as [label, value]}
          <div class="flex items-baseline gap-1.5">
            <dt class="text-base-content/50">{label}</dt>
            <dd class="font-mono tabular-nums text-base-content">{value}</dd>
          </div>
        {/each}
      </dl>
    {/if}

    <details class="dropdown dropdown-end">
      <summary class="btn btn-ghost btn-sm btn-circle text-base-content/40 hover:text-base-content">
        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/><path d="M12 17h.01"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>
        </svg>
      </summary>
      <div class="dropdown-content z-20 mt-2 card card-compact w-96 bg-base-100 border border-base-200 shadow-xl">
        <div class="card-body text-xs leading-relaxed">
          <h4 class="card-title text-sm">what's measured?</h4>
          <dl class="grid grid-cols-[5.5rem_1fr] gap-x-3 gap-y-2 text-base-content/70">
            <dt class="font-semibold text-base-content">density</dt>
            <dd>Hoyer of <code class="text-primary">h(x) = xᵀBx</code>. 0 = sparse, 1 = uniform.</dd>
            <dt class="font-semibold text-base-content">rank</dt>
            <dd>Effective rank, <code class="text-primary">(Σ|λ|)² / Σλ²</code>.</dd>
            <dt class="font-semibold text-base-content">support</dt>
            <dd>Encoder features composing <code class="text-primary">down[k]</code>.</dd>
            <dt class="font-semibold text-base-content">importance</dt>
            <dd>Wick self-Gram <code class="text-primary">tr(B)² + 2‖B‖²_F</code>; 100% = mean.</dd>
          </dl>
          <p class="text-base-content/50 pt-2 border-t border-base-200 mt-1">
            3D samples are reservoir-weighted by <code class="text-primary">(‖feats‖+ε)⁴</code> (A-ES);
            points far from the origin are over-represented vs. their natural frequency.
          </p>
        </div>
      </div>
    </details>
  </div>
</header>
