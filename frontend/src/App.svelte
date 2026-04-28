<script>
  import { loadFeather } from "./lib/feather.js";
  import Plot3D from "./lib/Plot3D.svelte";
  import Bars from "./lib/Bars.svelte";

  // Hardcoded for the MVP. Edit to point at any AE under artifacts/manifolds/.
  const BASE = "qwen3.5-0.8b";
  const NAME = "mixed-v2-l18-x16-b8-h30-nocenter-sharp";
  const ROOT = `/data/${BASE}/${NAME}`;

  let index = $state(null);
  let active = $state(null);
  let points = $state(null);
  let meta = $state(null);

  $effect(async () => {
    index = await (await fetch(`${ROOT}/index.json`)).json();
    active = index.ranked[0];
  });

  $effect(async () => {
    if (active == null) return;
    const id = String(active).padStart(5, "0");
    [points, meta] = await Promise.all([
      loadFeather(`${ROOT}/composite_${id}.feather`),
      (await fetch(`${ROOT}/composite_${id}.json`)).json(),
    ]);
  });
</script>

<div class="grid grid-cols-[14rem_1fr] h-screen">
  <aside class="border-r border-neutral-200 overflow-y-auto p-3 space-y-3">
    <h1 class="font-mono text-xs text-neutral-600">{BASE}<br />{NAME}</h1>
    {#if index}
      {#each [["ranked", index.ranked], ["random", index.random]] as [group, ids]}
        <section>
          <h2 class="text-xs uppercase text-neutral-500 mb-1">{group}</h2>
          <ul class="space-y-0.5">
            {#each ids as id}
              <li>
                <button
                  class="w-full text-left font-mono text-xs px-2 py-0.5 rounded {active === id
                    ? 'bg-blue-600 text-white'
                    : 'hover:bg-neutral-100'}"
                  onclick={() => (active = id)}>
                  {String(id).padStart(5, "0")}
                  <span class="text-neutral-500 ml-1">{index.scores[id].toFixed(3)}</span>
                </button>
              </li>
            {/each}
          </ul>
        </section>
      {/each}
    {/if}
  </aside>

  <main class="grid grid-cols-[1fr_22rem] gap-4 p-4">
    <div class="border border-neutral-200 rounded">
      {#if points}
        <Plot3D {points} />
      {/if}
    </div>
    <div class="space-y-4">
      {#if meta}
        {@const peak = Math.max(...meta.eigvals.map((v) => Math.abs(v)))}
        {@const spectrum = meta.eigvals.filter((v) => Math.abs(v) > 1e-3 * peak).sort((a, b) => a - b)}
        <div class="font-mono text-sm">
          composite <span class="text-blue-600">{meta.composite_id}</span> · hoyer
          {index?.scores[meta.composite_id]?.toFixed(3)}
        </div>
        <div class="h-40">
          <Bars values={spectrum} title="eigenvalue spectrum" />
        </div>
      {/if}
    </div>
  </main>
</div>
