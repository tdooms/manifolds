# Monarch composite — verification report

cotengra path search via `ReusableHyperOptimizer(slicing_reconf_opts={"target_size": 2**26}, minimize="combo")`,
driven through quimb's `tn.contract(optimize=opt)`. All numbers below are from this
documented integration. Source: `workspace/transient/monarch_report.py`.

## 1. Sanity vs dense Composite

Five random `x` at `(d_model=16, d_hidden=64, d_latent=32)`. Each row reports
the relative error between the quimb-monarch contraction and the dense torch
reference for the three loss components.

| trial | target_rel | cross_rel | recon_rel |
| --- | --- | --- | --- |
| 0 | 0.00e+00 | 1.11e-07 | 4.10e-07 |
| 1 | 0.00e+00 | 1.08e-07 | 4.54e-07 |
| 2 | 0.00e+00 | 2.48e-07 | 1.81e-07 |
| 3 | 2.51e-07 | 6.67e-08 | 1.92e-07 |
| 4 | 1.28e-07 | 1.10e-07 | 1.04e-07 |


**Max relative error across all 15 numbers:** `4.54e-07`.

## 2. Scaling — opt FLOPs and peak intermediate vs d_hidden

Sweep `√d_hidden ∈ {32, 64, 128, 256}` at fixed `d_model=1024`, `d_latent=8192`.

| d_h | s_h | quantity | opt_flops | naive_flops | peak_entries | num_tensors |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 32 | target | 4.10e+03 | 4.19e+06 | 1.00e+00 | 4 |
| 1024 | 32 | cross | 2.10e+06 | 1.51e+23 | 8.19e+03 | 16 |
| 1024 | 32 | recon_sq | 1.53e+07 | 2.38e+39 | 1.05e+06 | 28 |
| 4096 | 64 | target | 4.10e+03 | 4.19e+06 | 1.00e+00 | 4 |
| 4096 | 64 | cross | 5.78e+06 | 2.42e+24 | 8.19e+03 | 16 |
| 4096 | 64 | recon_sq | 5.65e+07 | 6.10e+41 | 4.19e+06 | 28 |
| 16384 | 128 | target | 4.10e+03 | 4.19e+06 | 1.00e+00 | 4 |
| 16384 | 128 | cross | 1.79e+07 | 3.87e+25 | 1.64e+04 | 16 |
| 16384 | 128 | recon_sq | 2.16e+08 | 1.56e+44 | 1.68e+07 | 28 |
| 65536 | 256 | target | 4.10e+03 | 4.19e+06 | 1.00e+00 | 4 |
| 65536 | 256 | cross | 6.11e+07 | 6.19e+26 | 6.55e+04 | 16 |
| 65536 | 256 | recon_sq | 8.46e+08 | 4.00e+46 | 6.71e+07 | 28 |


![FLOPs vs d_hidden](../figures/monarch_flops_vs_dh.png)
![Peak intermediate vs d_hidden](../figures/monarch_peak_vs_dh.png)

## 3. Production shape: `(1024, 16384, 8192)`

| quantity | opt_flops | naive_flops | peak_entries | num_tensors |
| --- | --- | --- | --- | --- |
| target | 4.097e+03 | 4.194e+06 | 1.000e+00 | 4 |
| cross | 1.787e+07 | 3.869e+25 | 1.638e+04 | 16 |
| recon_sq | 2.163e+08 | 1.561e+44 | 1.678e+07 | 28 |
| model_norm | 1.125e+11 | 2.767e+19 | 2.684e+08 | 12 |


## 4. Cross-monarch similarity and per-latent ‖B_k‖²

- `⟨A, B⟩` (two random monarchs): quimb `+3.421564e-04` vs dense `+3.421567e-04` → rel diff `1.02e-06`.
- Per-latent `‖B_k‖²` (shape `[32]`): max rel diff `1.19e-07`.
  Range `[1.746e-04, 5.877e-03]`, mean `1.793e-03`.

## 5. Reproduce

```bash
uv run python workspace/transient/monarch_report.py
```

Regenerates this file and the two figures under `artifacts/figures/`.
