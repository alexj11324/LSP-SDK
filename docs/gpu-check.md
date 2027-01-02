# Historical GPU checks · 2027-01-01

The timings, checksums and visual observations here belong to the recorded builds. Some H3 exports used post-decode RGB edge corrections. The current SDK preserves decoder output and performs edits inside the frozen model. The older MP4s cannot certify this boundary or the visual quality of a new render. See the [engineering review](engineering-review.md) for current evidence.

## MiniMax H3 on Colab G4

The NVIDIA RTX PRO 6000 Blackwell Server Edition ran MiniMax H3 with Torch 2.14.1+cu130, Diffusers 0.44.0 and Transformers 5.24.1. Both source takes used 30 sampling steps. Each recorded 10 attention interventions and three local re-noising steps. All four retained videos were checked against their run reports and decoded as 124 frames at 1344 × 768, 24 fps. Each run's parameter digests matched before and after the edit.

| Retained video | Seed | Seconds | SHA-256 prefix |
| --- | ---: | ---: | --- |
| [Night Mail](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/night-mail.mp4) | 1701 | 1272.2 | `d59b349c59b8` |
| [Night Mail, reframed](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/night-mail-reframed.mp4) | 42 | 104.4 | `dad78b656ef2` |
| [Harbor Lights](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor.mp4) | 516 | 1318.9 | `d9dedcb8fb07` |
| [Harbor Lights, reframed](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor-reframed.mp4) | 42 | 105.4 | `865c7750acc2` |

The two camera runs used the same exported program with different inputs. They moved encoder features without diffusion steps. The hosted notebook recorded peak allocated CUDA memory of about 84 GB for generation from the Night Mail image and 73 GB for text-only generation. These are observations on one machine, including model loading and verification in elapsed times. They do not establish a minimum VRAM requirement.

The [return program](../examples/camera-return) also ran on the G4. Two decoder-gradient updates changed only the last latent slice. The normalized pixel error over the last four frames fell from 0.00030645 to 0.00029440 before the historical RGB seam correction. A weak overlapping tracker still caught part of a lamp in that take. The [later historical pass](../README.md#what-changed-at-the-edge-of-the-lamp) resolves competing tracks. Replaying the return and Night Mail camera paths on the G4 found 3,163 and 1,185 exposed cells respectively. These are positions proposed for repair by the preview, with no denoising in either run.

A separate 24-step repair on the one-way Harbor Lights path selected 3,080 of 149,184 positions. Comparing the two captured latent grids element by element confirmed that all selected positions changed and every other position stayed equal. A visible gap in the railing near the keeper’s shoulder remained. For an application that needs straight unbroken structures, inspect the footage before accepting the edit.

## Timed sky edit on the G4

An [early draft](h3.md#change-a-setting) duplicated the crane. The [revised take](assets/harbor-sky-compare.webp) used seed 834, 30 denoising steps and 24 text attention interventions. The captured clean sample matched the Harbor Lights source at all 122,926 held positions. It changed 26,258 editable positions. This check applies to the latent grid before decoding and the RGB edge correction used in that run. It does not imply identical RGB pixels. Elapsed time was 926.9 seconds and the MP4 checksum begins with `f3456d305f7a`.

## Night Mail continuation on the G4

The [second shot](h3.md#continue-a-shot) used seed 1701, 30 steps and 14 attention interventions. Its first seven latent slices matched the last seven slices of the previous sample exactly. The take used the already loaded H3 pipeline and took 550.5 seconds. The [full sequence](https://raw.githubusercontent.com/alexj11324/LSP-SDK/main/docs/assets/night-mail-story.mp4) contains 226 frames at 24 fps. Its checksum begins with `a47c8983946e`. The original and continuation shots each contain 124 frames and share 22 frames of context.

## Qwen Image and Wan on Colab A100

A Google Colab A100-SXM4 with 40 GiB ran the SDK CLI entry point over Qwen Image and Wan. This was an engineering check of the local runtime. No holdout, benchmark or provider comparison was run.

The CUDA host used Python 3.13.18, its preinstalled PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130, Diffusers 0.36.0, Transformers 4.57.3 and Accelerate 1.12.0. This historical run predates the H3 package pins in [pyproject.toml](../pyproject.toml). A full Docker build, RunPod queue delivery and hosted Studio calls have not been verified.

- **Wan 2.1 T2V 1.3B.** Seed 42, 30 steps. Post-step updates 13 through 16 changed latents. The clip shows a red ball with little motion. An earlier, stronger 12-step program had substantial artifacts and failed to produce the intended object.
- **Encoder edit.** The SDK re-encoded the 17-frame clip with the pinned Wan VAE, moved features and decoded the result. Red-pixel centroids were at 22%, 50% and 78% of the frame width for frames 0, 8 and 16. This example needs a visible isolated red object. Surrounding features stretched during that edit.
- **Qwen-Image.** Seed 42, 12 steps with model CPU offload. Updates 4 through 7 changed latents. The result contains a mug with a ghosted copy on the left. The direct patch transfer does not reliably relocate objects.
- **Component checks.** Wan's pretrained decoder propagated a masked gradient within the configured 0.02 update limit. A source-anchoring check preserved unmasked latent values. A separate BF16 transformer forward pass with synthetic text embeddings confirmed attention bias hooks in blocks 0 and 1. This does not establish temporal consistency or semantic quality.

The image and both retained videos decoded locally at 384 × 256. Each video contained 17 frames at 8 fps. Media SHA-256 checksums matched the downloaded reports. Named model parameters hashed identically before and after each generation and the VAE edit. Download, host memory paging, offload and full parameter hashing can dominate runtime.

To collect fresh evidence with the current SDK, install the [GPU extra](../README.md#run-locally-on-a-gpu) and run these commands from the repository root. Compare each export with its own report.

```sh
lsp run examples/qwen-image --inputs examples/qwen-image/inputs.json --seed 42 --max-steps 12 --output runs/image
lsp run examples/wan --inputs examples/wan/inputs.json --seed 42 --max-steps 30 --output runs/video
lsp replay runs/image/run.json --max-steps 12 --output runs/replay
```

See [the Wan edit](scene.md) for the second pass. Exact outputs depend on the GPU and library versions. The optional GPU tests separately exercise the worker function on CUDA and are skipped unless explicitly enabled.

## Revised motion edit · Colab G4

The original A100 edit stretched table grain and moved the horizon. The revised example used the same saved 17-frame Wan source on an RTX PRO 6000 Blackwell Server Edition. It kept the target path unchanged. The first masked version left a seam. After separating the causal taps, the seam was gone, but a first attempt at local repair restored a red ghost via UniPC's previous correction. Resetting that history on replacement removed it.

In the final run, the decoded ball center was at x = 84.4, 192.0 and 299.6 px on frames 0, 8 and 16 of the 384 px frame. The table edge measured near 118 and 128 px at the two sides on all three frames. Mean per-channel temporal standard deviation in rows 228–249 was 0.45 on an 8-bit scale, down from 12.48 with the old warp. The decoder's soft contour error fell from 0.00212 to 0.00181 across the three gradient evaluations. Both encoder and full pipeline parameter hashes matched before and after. These are diagnostics for one clip. They do not demonstrate generalization or parity with CMU.

The seven public [CMU skill descriptions](https://github.com/latent-space-programming/latent-space-programming.github.io/blob/main/diagrams.js) guide the SDK. A coding model can inspect the result, change the program and rerun it. The example is the resulting program and contains no embedded LLM. Scene swaps, aligned span reuse, camera compensation and parallax have separate CPU tests. The G4 clip does not require those operations.

The implementation is independent. Earlier builds consulted the MIT-licensed [lsp-lab operators](https://github.com/FranprzDev/lsp-lab/blob/86cba57122a1efc53dbd21bc0cbf752314877a5d/lsp_ops.py) and earlier public video pipelines for mask semantics and temporal alignment. Post-decode RGB edge correction has been removed from the current model-only workflow; see [the H3 guide](h3.md#references) and [the engineering review](engineering-review.md).
