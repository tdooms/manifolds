<script>
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { BASE, NAME } from "$lib/data.js";
  import HelpPopover from "./HelpPopover.svelte";

  let isComposite = $derived(page.url.pathname.includes("/composite/"));
  let view = $derived(page.url.searchParams.get("view") === "umap" ? "umap" : "scatter");

  let stats = $derived.by(() => {
    if (!isComposite || !page.data?.meta || !page.data?.index) return null;
    const id = page.data.meta.composite_id;
    const idx = page.data.index;
    const importancePct = idx.importance[id] * idx.ids.length * 100;
    const fmt = importancePct >= 100 ? importancePct.toFixed(0)
              : importancePct >= 1   ? importancePct.toFixed(1)
                                     : importancePct.toFixed(2);
    return {
      density: idx.density[id].toFixed(3),
      rank: idx.eff_rank[id].toFixed(2),
      support: idx.nnz[id],
      importance: `${fmt}%`,
    };
  });
</script>

<header class="flex items-center gap-3 px-6 h-12 min-h-12 border-b border-base-200 text-sm">
  <a href="{base}/" class="font-semibold tracking-tight"><span class="text-primary">b</span>ae</a>
  <span class="text-base-content/30">·</span>
  <span class="font-mono text-xs text-base-content/70">{BASE}</span>
  <span class="text-base-content/30">·</span>
  <span class="font-mono text-xs text-base-content/70 truncate max-w-[22rem]">{NAME}</span>
  {#if isComposite}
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
            class="join-item btn btn-xs normal-case font-normal {view === v ? 'btn-primary' : 'btn-ghost'}">
            {v}
          </a>
        {/each}
      </div>
    {/if}
    <HelpPopover>
      <p class="font-medium text-base-content mb-2">what's measured?</p>
      <p><b>density</b> · Hoyer of <code>h(x) = xᵀBx</code> across the cache stream. 0 = sparse / selective firing, 1 = uniform.</p>
      <p class="mt-2"><b>rank</b> · effective rank of the bilinear form <code>B</code>: <code>(Σ|λ|)² / Σλ²</code>.</p>
      <p class="mt-2"><b>support</b> · number of encoder features composing this bilinear form (nnz of <code>down[k]</code>).</p>
      <p class="mt-2"><b>importance</b> · Wick-corrected self-Gram <code>tr(B)² + 2‖B‖²_F</code>, normalised so the mean composite reads <b>100%</b>.</p>
      <p class="mt-2 text-base-content/60">3D scene samples are reservoir-weighted by <code>(‖feats‖+ε)⁴</code> (A-ES), so the cloud reads denser at the tails than uniform sampling would.</p>
    </HelpPopover>
  </div>
</header>
