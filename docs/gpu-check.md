# GPU functional check · 2027-01-01

A Google Colab A100-SXM4 with 40 GiB ran the SDK CLI entry point over both pinned checkpoints. This was an engineering check of the local runtime. No holdout, benchmark or provider comparison was run.

The CUDA host used Python 3.13.18, its preinstalled PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130, Diffusers 0.36.0, Transformers 4.57.3 and Accelerate 1.12.0. The package's GPU extra pins a different Torch pair (2.8.0 and 0.23.0) used for the offline CPU tests. A full Docker build, RunPod queue delivery and hosted Studio calls have not been verified.

- **Wan 2.1 T2V 1.3B.** Seed 42, 30 steps. Post-step updates 13 through 16 changed latents. The clip shows a red ball with little motion. An earlier, stronger 12-step program had substantial artifacts and failed to produce the intended object.
- **Encoder edit.** The SDK re-encoded the 17-frame clip with the pinned Wan VAE, moved features and decoded the result. Red-pixel centroids were at 22%, 50% and 78% of the frame width for frames 0, 8 and 16. This example needs a visible isolated red object. Surrounding features stretch during the edit.
- **Qwen-Image.** Seed 42, 12 steps with model CPU offload. Updates 4 through 7 changed latents. The result contains a mug with a ghosted copy on the left. The direct patch transfer does not reliably relocate objects.
- **Component checks.** Wan's pretrained decoder propagated a masked gradient within the configured 0.02 update limit. A source-anchoring check preserved unmasked latent values. A separate BF16 transformer forward pass with synthetic text embeddings confirmed attention bias hooks in blocks 0 and 1. This does not establish temporal consistency or semantic quality.

The image and both retained videos decoded locally at 384 × 256. Each video contained 17 frames at 8 fps. Media SHA-256 checksums matched the downloaded reports. Named model parameters hashed identically before and after each generation and the VAE edit. Download, host memory paging, offload and full parameter hashing can dominate runtime.

To repeat the generation and edit, use the [README commands](../README.md#run-locally-on-a-gpu). Exact outputs depend on the GPU and library versions. The optional GPU tests separately exercise the worker function on CUDA and are skipped unless explicitly enabled.

## Revised motion edit · Colab G4

The original A100 edit stretched table grain and moved the horizon. The revised example used the same saved 17-frame Wan source on an RTX PRO 6000 Blackwell Server Edition. It kept the target path unchanged. The first masked version left a seam. After separating the causal taps, the seam was gone, but a first attempt at local repair restored a red ghost via UniPC's previous correction. Resetting that history on replacement removed it.

In the final run, the decoded ball center was at x = 84.4, 192.0 and 299.6 px on frames 0, 8 and 16 of the 384 px frame. The table edge measured near 118 and 128 px at the two sides on all three frames. Mean per-channel temporal standard deviation in rows 228–249 was 0.45 on an 8-bit scale, down from 12.48 with the old warp. The decoder's soft contour error fell from 0.00212 to 0.00181 across the three gradient evaluations. Both encoder and full pipeline parameter hashes matched before and after. These are diagnostics for one clip. They do not demonstrate generalization or parity with CMU.

The seven public [CMU skill descriptions](https://github.com/latent-space-programming/latent-space-programming.github.io/blob/main/diagrams.js) guide the SDK. A coding model can inspect the result, change the program and rerun it. The example is the resulting program and contains no embedded LLM. Scene swaps, aligned span reuse, camera compensation and parallax have separate CPU tests. The G4 clip does not require those operations.

The implementation is independent. We consulted the MIT-licensed [lsp-lab operators](https://github.com/FranprzDev/lsp-lab/blob/86cba57122a1efc53dbd21bc0cbf752314877a5d/lsp_ops.py) and [whitebox video pipeline](https://github.com/chenelex5-gif/whitebox-latent-space-programming/blob/0af952aa0b608b840af54dda4d2f9466074827e5/scripts/run_r1_h3_v2v_3d_recamera.py) for mask semantics, temporal alignment and edge handling. We did not run their checkpoints or copy their code.
