# Environment

Verified on 2026-12-14 from the running session.

## Hardware

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB VRAM, driver 610.91 |
| System RAM | 16 GB |
| OS | Windows (win32), PowerShell 5.1 shell |
| Free disk at start | ~40 GB on C: |

## Software

| Package | Version |
|---|---|
| Python | 3.12.10 |
| torch | 2.12.0+cu126 |
| transformers | 5.19.0 |
| datasets | 4.3.0 |
| huggingface_hub | 1.33.0 |
| tokenizers | 0.23.2 |
| safetensors | 0.8.0 |
| accelerate | 1.15.0 |
| numpy | 2.4.6 |
| scipy | 1.18.0 |
| scikit-learn | 1.8.0 |
| pandas | 2.2.3 |
| matplotlib | 3.11.0 |
| plotly | 7.2.0 |
| umap-learn | 0.6.0 |
| imageio | 2.37.3 |
| imageio-ffmpeg | 0.6.0 |
| pytest | 9.0.3 |

CUDA is available and a float16 matmul was verified on the GPU.
`flash-linear-attention` and `causal_conv1d` are not installed; Qwen3.5 runs
with transformers' reference kernels, which are slower but numerically
equivalent. No quantization is used in any primary experiment.
