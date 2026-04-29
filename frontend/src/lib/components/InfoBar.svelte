<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME } from "$lib/data.js";

  let view = $derived(page.url.searchParams.get("view") === "umap" ? "umap" : "scatter");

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
</script>

<header class="flex items-center gap-3 px-6 h-12 min-h-12 border-b border-base-200 text-sm">
  <a href="{base}/" class="font-semibold tracking-tight"><span class="text-primary">b</span>ae</a>
  <span class="text-base-content/30">·</span>
  <span class="font-mono text-xs text-base-content/70">{BASE}</span>
  <span class="text-base-content/30">·</span>
  <span class="font-mono text-xs text-base-content/70 truncate max-w-[22rem]">{NAME}</span>
  {#if stats}
    <span class="text-base-content/30">·</span>
    <span class="font-mono">{page.params.id}</span>
  {/if}

  <div class="ml-auto flex items-center gap-4">
    {#if stats}
      <div class="flex gap-4 text-xs text-base-content/70 tabular-nums">
        <span>density <span class="text-base-content">{stats.density}</span></span>
        <span>rank <span class="text-base-content">{stats.rank}</span></span>
        <span>support <span class="text-base-content">{stats.support}</span></span>
        <span>importance <span class="text-base-content">{stats.importance}</span></span>
      </div>
    {:else}
      <div role="group" class="join">
        {#each ["scatter", "umap"] as v}
          <a
            href="{base}/{v === 'scatter' ? '' : `?view=${v}`}"
            class="join-item btn btn-xs normal-case font-normal {view === v ? 'btn-primary' : 'btn-ghost'}">{v}</a>
        {/each}
      </div>
    {/if}
    <details class="dropdown dropdown-end">
      <summary class="btn btn-ghost btn-xs btn-circle text-base-content/50">?</summary>
      <div class="dropdown-content z-20 mt-2 w-80 p-4 bg-base-100 border border-base-200 rounded-lg shadow-lg text-xs leading-relaxed text-base-content/80">
        <p><b>density</b> Hoyer of <code>h(x) = xᵀBx</code>; 0 = sparse, 1 = uniform.
        <b>rank</b> <code>(Σ|λ|)² / Σλ²</code>.
        <b>support</b> # encoder features in <code>down[k]</code>.
        <b>importance</b> Wick self-Gram <code>tr(B)² + 2‖B‖²_F</code>; 100% = mean.</p>
        <p class="mt-2 text-base-content/60">3D samples are reservoir-weighted by <code>(‖feats‖+ε)⁴</code> (A-ES) — points away from origin are over-represented.</p>
      </div>
    </details>
  </div>
</header>
