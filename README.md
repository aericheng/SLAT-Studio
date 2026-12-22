# SLAT-Studio

![SLAT-Studio teaser](project-page/static/images/teaser.png)

Downstream 3D tasks built on [Microsoft TRELLIS](https://github.com/microsoft/TRELLIS) and its
**Structured LATent (SLAT)** representation.

Where TRELLIS goes text/image → 3D, SLAT-Studio takes an **existing 3D asset + a text prompt** and
edits it in SLAT space — generate, restyle, region-edit, morph, and inpaint. TRELLIS is vendored
**unmodified** as a submodule under `third_party/TRELLIS`; all new logic lives in `slat_studio` and
only *imports* `trellis.*` (custom sampling is done by subclassing).

> **About this fork.** SLAT-Studio is a five-person final project for NYCU Computer Vision (Spring 2026);
> the upstream repository is [Sytwu/SLAT-Studio](https://github.com/Sytwu/SLAT-Studio). The SLAT editing
> pipeline, the Gradio app and the project page were written by my teammates. My part is the robustness
> study below; I also helped revise the report. After the original experiment scripts were lost, I rebuilt
> the ones in [`experiments/`](experiments/), which cover my robustness study and the material-limitation
> cases analysed by a teammate. The contribution table is the "Work Assignment Plan" at the end of the
> [report](report/report.pdf).

## Robustness study: how much do bad inputs change what TRELLIS generates? (my part)

TRELLIS v1 image-to-3D was run on 6 objects under 16 input perturbations, and every result was compared
with the result from the clean input using CLIP ViT-L/14 similarity over four rendered views.

![CLIP similarity to the clean-input result, per perturbation](experiments/reference_scores/robustness_summary.png)

- Gaussian blur up to sigma 3, JPEG quality 10, a black or uniform-noise background (`bg_natural` in the
  CSV), and a black square whose side is up to 30 % of the image height leave the output close to the clean
  one (mean similarity 0.94 to 0.97). Blur at sigma 5 drops to 0.89.
- Losing resolution or texture hurts most: downscaling to 32 px (0.79), a Canny edge map (0.80) and
  downscaling to 64 px (0.83). Rotating the input by 90 degrees (0.83) hurts more on average than rotating it by 180 (0.86), though not for every object.
- A pitfall found on the way: preprocessing the input twice makes TRELLIS remove the background a second
  time, which cut thin structures (the dragon lost its wings). See [`experiments/README.md`](experiments/README.md).

The numbers come from `experiments/reference_scores/clip_scores.csv` (the scores of the original June 2026
run). Reproduce the table and the figure from that file, without a GPU or TRELLIS:

```bash
pip install matplotlib && python experiments/summarize_scores.py
```

The scripts that generate the assets were rebuilt in December 2026 after the originals were lost; what was
and was not re-run is listed in [`experiments/README.md`](experiments/README.md). Six objects and one
similarity metric make this a small study, not a benchmark.

## Setup

We reuse TRELLIS's CUDA environment. Build it once into a conda env named `trellis`, matching
`CUDA_HOME` to the env's pinned `pytorch-cuda=11.8`:

```bash
git clone --recurse-submodules git@github.com:Sytwu/SLAT-Studio.git && cd SLAT-Studio
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
cd third_party/TRELLIS
. ./setup.sh --new-env --basic --xformers --flash-attn \
    --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
```

Requires Linux + an NVIDIA GPU (16 GB+ VRAM), a CUDA toolkit, and conda. See
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for the verified host config and known gotchas.

## Run the Gradio app

The script sets `PYTHONPATH`/CUDA env and launches all tabs (Generate, Restyle, Edit, Morph,
Inpaint, Bridge) on [http://localhost:7860](http://localhost:7860):

```bash
bash scripts/run_app.sh
```

The pipeline loads lazily on first use, so the UI comes up immediately. Gradio does **not**
hot-reload — restart the script to pick up code edits.
