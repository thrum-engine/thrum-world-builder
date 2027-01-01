# MiniMax H3 Image ComfyUI recipes

Contents: [Graph wiring and pinned weights](#graph-wiring-and-pinned-weights) · [Sizes and measured times](#sizes-and-measured-times) · [Alternative samplers and schedules](#alternative-samplers-and-schedules) · [Quantization, reference caps, and VAEs](#quantization-reference-caps-and-vaes) · [Optional LoRAs](#optional-loras) · [RunPod GPU sizing and leases](#runpod-gpu-sizing-and-leases)

## Graph wiring and pinned weights

The pinned manifest at `world-builder/craft/proof/83-body/h3-models.json` uses three files on ComfyUI commit `1d52500c4f` or newer:

- `UNETLoader` (`weight_dtype = "default"`): `minimax_h3_image_pruned_int8_convrot.safetensors`
- `CLIPLoader` (`type = "minimax"`): `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
- `VAELoader`: `minimax_h3_image_vae_fp16.safetensors`

Wire built-in nodes as `LoadImage` (`images.image_1..N`) → `MiniMaxH3ImageConditioning` (connect both `clip` and `vae`; omitting `vae` routes references through vision only and drops pixel fidelity) → `BasicGuider` + `RandomNoise` + `BasicScheduler` + `SamplerLCM` → `SamplerCustomAdvanced` (using `MiniMaxH3ImageConditioning`'s latent output) → `VAEDecode` → `SaveImage` (lossless PNG). Shrink a copy afterwards if a delivery needs it.

## Sizes and measured times

Keep width and height as multiples of 64. All times are for one picture with `SamplerLCM`, 6 steps, models already loaded.

| Use | Size | MP | A40 (48 GB, ~$0.59/h) | L40S (48 GB, ~$1.09/h) |
|---|---|---:|---:|---:|
| Draft of a wide sheet, words only | `3456 × 1728` | 6 | 21 s | 8 s |
| Wide sheet, words only | `6912 × 3456` | 24 | 70 s | – |
| Final wide sheet, words only | `11008 × 5504` | 61 | 270 s | 130 s |
| Largest tried, words only | `12032 × 6016` | 72 | – | 171 s |
| Draft of a tall sheet, 3 references | `1664 × 2496` | 4 | 67 s | – |
| Tall sheet, 3 references | `3328 × 4992` | 17 | 122 s | – |
| Tall sheet, 3 references | `5632 × 8448` | 48 | 350–370 s | – |
| Tall sheet, 3 references | `6336 × 9504` | 60 | about 480 s (estimated) | 235 s, loading included |

A picture costs about the same on both cards (4–5 cents at 61 MP), so take the L40S when waiting matters. Community reports for 61 MP on an RTX 5090 are 110 s, for 48 MP on an RTX 5080 162 s, and 48 MP runs on 16 GB cards.

**A draft that suddenly takes a minute is swapping models.** The text model needs 26 GB and the image model 20 GB, which do not fit together into 48 GB. ComfyUI swaps them whenever the words change or a picture is sent along. Rolling more seeds with unchanged words and no references avoids it. VRAM near 98% while drawing is normal.

For storing or sending large pictures, AVIF keeps a 48 MP picture at about 4 MB (a community report). Programs that read pixels need the PNG.

## Alternative samplers and schedules

Switch away from the `SamplerLCM` + `simple` 6-step baseline only when testing a specific defect, changing one parameter at a time:

| Option | Configuration | When to try it | Tradeoffs |
|---|---|---|---|
| **LCM + `bong_tangent`** | `SamplerLCM` (`s_noise = 1.10`, `s_noise_end = 0.90`) + `bong_tangent`, `8` steps, 16–20 MP | Multi-reference edits (4–7 refs) needing smoother mid-step transitions | ~30% slower than 6 steps |
| **`H3RealismSampler`** | `igorls/comfyui-h3-sampler` (pinned in `world-builder/craft/proof/83-body/h3-turn-models.json`): `spectral 6` (highest likeness), or `spectral + texture 8` / `texture 8 (v1.1 classic)` with `eta = 0.65–0.85`, `spectral_cutoff = 0.25`, `hf_scale = 1.0`, `detail = 0.07`, `texture_from = 0.55` | Skin looks too smooth at 16 MP even after clean optical prompting | Requires custom node; can darken brows or boost grain (`world-builder/craft/proof/83-body/H3-TURN.md`) |
| **WAS `H3 Image Sampler`** | WAS Node Suite v3 (`mode = progressive`, `start_scale = 0.50`, `grow_at = 1`, `renoise_steps = 1`, `noise_scale = 1`) + `simple`, `6` steps | Local runs of 2–4 MP on a small card | Requires the WAS v3 custom node; at 48–61 MP the plain sampler needs no help |

## Regrowing a view larger

This brings real pores, lines and fine freckles into one view of a sheet and keeps the person. In our test it kept a face likeness of .87 to the view it started from.

1. Cut the view out of the sheet and enlarge it with Lanczos to the final size: 61 MP for a head (about 0.036 mm a pixel), 24 MP for a whole figure.
2. Encode it with the VAE and add noise up to step 3 of 6 (sigma .75).
3. Draw the remaining steps with `SamplerLCM` from the words that made the person, without references. Leave out what the view doesn't show, such as hair on a shaved head.

Starting at step 2 already gives another person (.71). Using the view as a reference instead keeps the likeness and loses the skin. The studio does this in `world-builder/craft/thrum_pipeline/playground/sheets/grow.py`. An enlarger alone, with or without H3, adds no detail that is hers.

## Quantization, reference caps, and VAEs

- **Upload cap:** Upload lossless RGB PNGs without pre-shrinking below 2048 px short edge (cap only oversized inputs above ~3072 px to bound transfer time). The model reads a reference at 2048 px on its short side whatever the size of the target, so larger uploads bring nothing.
- **Quantization:** `pruned_int8_convrot` matches BF16 closely and fits on a 48 GB A40 at 47.6 MP (~48.2 GB peak cached VRAM). Lower quants (`NVFP4`, `W4A8`, Unsloth `UD-Q4/5_K_XL` GGUF) shift composition slightly; never switch quants mid-comparison.
- **Alternative VAE:** `PrunaAI/P-H3-Image-Comfy` VAE is cited in community threads for crisper micro-detail; test it only in an isolated A/B comparison separate from the pinned `minimax_h3_image_vae_fp16.safetensors` manifest.

## Optional LoRAs

Test one adapter at a time with prompt, seed, resolution, and references fixed. Do not enable unverified LoRAs across a full turnaround batch.

- **`banyenbkk/H3_Image_Reference_Fidelity`** (epoch 10, strength `1.0`, no trigger; pinned in `world-builder/craft/proof/83-body/h3-turn-models.json`): tightens face and proportion retention across angles when base H3 drifts.
- **Realism Slider LoRAs** (positive strength `0.4–1.0`): cut glossy/plastic sheen, but check neutral colour plates carefully because stylized colour grading can bias diffuse skin albedo.

## RunPod GPU sizing and leases

- **Global Volume (`thrum-h3-models`):** mount at `/workspace/thrum-models` (first 100 GB free; the 3 pinned H3 weights total 49.3 GB). `runpod_client.py` auto-mounts it and copies cached weights onto local NVMe (`ComfyUI/models/`) rather than symlinking directly to the FUSE mount — direct FUSE symlinks force ComfyUI into slow `fast_disk=False` paging on 48 GB GPUs. Defaults to `ANY` region across RunPod Secure Cloud (optional `H3_GLOBAL` filter) with 100 GB container disk.
- **Tier 1 (Pre-approved, ≤ $1.10/h):** `NVIDIA A40` (48 GB, ~$0.59/h), `RTX A6000` ($0.69/h), `L40` ($0.82/h), `L40S` ($1.09/h), `RTX 6000 Ada` ($1.09/h).
- **Tier 2 (burst, ~$2.09–$2.19/h):** `NVIDIA A100 80GB PCIe` / `A100-SXM4-80GB`. 80 GB hold both models at once, so nothing is swapped; for pictures from words alone a 48 GB card is enough.
- **Tier 3/4 (Explicit approval required):** `RTX PRO 6000 Blackwell*` (experimental/premium), `H100*` ($2.89–$4.39/h), `H200*` ($3.79–$5.29/h), `B200`/`B300` ($8.99–$9.29/h). `create_h3_pod` blocks these unless `confirm_explicit_gpu=True`.
- **Lease safety:** leave at least 10 minutes on the `stopAt` lease before launching a 48–61 MP job, fetch and checksum PNGs before termination, and confirm pod deletion through the API.
