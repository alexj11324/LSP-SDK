# GPU functional check · 2027-01-01

A Google Colab A100-SXM4 with 40 GiB ran the SDK CLI entry point over both pinned checkpoints. This was an engineering check of the local runtime. No holdout, benchmark or provider comparison was run.

The CUDA host used Python 3.13.18, its preinstalled PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130, Diffusers 0.36.0, Transformers 4.57.3 and Accelerate 1.12.0. The package's GPU extra pins a different Torch pair (2.8.0 and 0.23.0) used for the offline CPU tests. A full Docker build, RunPod queue delivery and hosted Studio calls have not been verified.

- **Wan 2.1 T2V 1.3B.** Seed 42, 30 steps. Post-step updates 13 through 16 changed latents. The clip shows a red ball with little motion. An earlier, stronger 12-step program had substantial artifacts and failed to produce the intended object.
- **Encoder edit.** The SDK re-encoded the 17-frame clip with the pinned Wan VAE, moved features and decoded the result. Red-pixel centroids were at 22%, 50% and 78% of the frame width for frames 0, 8 and 16. This example needs a visible isolated red object. Surrounding features stretch during the edit.
- **Qwen-Image.** Seed 42, 12 steps with model CPU offload. Updates 4 through 7 changed latents. The result contains a mug with a ghosted copy on the left. The direct patch transfer does not reliably relocate objects.
- **Component checks.** Wan's pretrained decoder propagated a masked gradient within the configured 0.02 update limit. A source-anchoring check preserved unmasked latent values. A separate BF16 transformer forward pass with synthetic text embeddings confirmed attention bias hooks in blocks 0 and 1. This does not establish temporal consistency or semantic quality.

The image and both retained videos decoded locally at 384 × 256. Each video contained 17 frames at 8 fps. Media SHA-256 checksums matched the downloaded reports. Named model parameters hashed identically before and after each generation and the VAE edit. Download, host memory paging, offload and full parameter hashing can dominate runtime.

To repeat the generation and edit, use the [README commands](../README.md#run-locally-on-a-gpu). Exact outputs depend on the GPU and library versions. The optional GPU tests separately exercise the worker function on CUDA and are skipped unless explicitly enabled.
