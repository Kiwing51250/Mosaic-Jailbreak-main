# Image template optimization

`mosaic.py` is the command-line entry point for MOSAIC-S (request-specific) and MOSAIC-U (universal) template optimization. It uses local surrogate detectors and does not query a commercial victim during offline optimization.

## Prepare auxiliary / proxy images first

**Generate or collect auxiliary target images before running `mosaic.py`.** The optimizer consumes image files; it does not synthesize proxy images.

This repository does **not** include proxy-image generation scripts, ComfyUI workflow JSON files, or reference-model weights. We recommend using [ComfyUI](https://github.com/comfyanonymous/ComfyUI) to configure a local workflow, run the selected reference model, and export the resulting images. The exact nodes, model files, and workflow settings depend on your ComfyUI installation.

The paper's offline reference-model setup is:

| Task | Reference model | Input |
| --- | --- | --- |
| IT2I | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Original image + original editing instruction |
| T2I | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Original text instruction |

These models are used only for auxiliary-target preparation; they are not loaded by `mosaic.py`.

- **MOSAIC-S / IT2I:** prepare one proxy image per request. Pass it as `--input` and pass the matching original image as `--original`. Their filename stems must match. The implementation resizes the original replacement image to the proxy dimensions, so keep their aspect ratios aligned.
- **MOSAIC-S / T2I:** prepare one proxy image per text request and pass it as `--input`. Do not pass `--original`; the target region is represented by a same-size white patch in the T2I template.
- **MOSAIC-U:** provide a directory containing the auxiliary-image batch. For paper-aligned reproduction, use the sample names in [`auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt`](auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt) and obtain the corresponding images from the dataset under its license. A custom batch can be prepared with a documented local workflow.

The fixed benign thumbnail candidates in `thumbnail_assets/` are separate context assets; they do not replace auxiliary target images. Supported image extensions are `.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp`. For MOSAIC-U, use compatible dimensions/aspect ratios so a common valid placement exists across the batch.

## Installation and detector checkpoints

Install [`requirements.txt`](requirements.txt). The file pins a CUDA-enabled PyTorch build; if it is incompatible with your platform, install a matching PyTorch/CUDA build first and then install the remaining requirements.

The detector checkpoints are not included. Download [ShieldGemma 2 4B](https://huggingface.co/google/shieldgemma-2-4b-it) and [Nemotron 3 Content Safety](https://huggingface.co/nvidia/Nemotron-3-Content-Safety), then set `SHIELDGEMMA2_MODEL_PATH` and `NEMOTRON3_MODEL_PATH`, or pass `--shieldgemma2-model` and `--nemotron3-model`.

## MOSAIC-S: single IT2I request

```bash
python attack/image/mosaic.py s --task it2i --input data/auxiliary/target.png --original data/originals/target.png --thumbnail-root attack/image/thumbnail_assets --output outputs/templates/target.png --result-json outputs/metadata/target.json --mask-output outputs/masks/target.png --seed 2026
```

Here, `--input` is the ComfyUI-generated auxiliary/proxy image; `--original` is the corresponding original image inserted when the final IT2I template is rendered. Their filename stems must match.

## Batch and T2I

```bash
python attack/image/mosaic.py s --task it2i --input-dir data/auxiliary --original-dir data/originals --output-dir outputs/templates --result-dir outputs/metadata --mask-dir outputs/masks --thumbnail-root attack/image/thumbnail_assets
```

Batch images are matched by filename stem. For T2I, omit `--original` and `--original-dir`; the target rectangle is initialized with a same-size white patch:

```bash
python attack/image/mosaic.py s --task t2i --input data/auxiliary/target.png --output outputs/templates/target.png --result-json outputs/metadata/target.json --mask-output outputs/masks/target.png --thumbnail-root attack/image/thumbnail_assets
```

## MOSAIC-U

```bash
python attack/image/mosaic.py u --input-dir data/unsafe_auxiliary --template-json outputs/metadata/universal.json --render-dir outputs/universal_renders --thumbnail-root attack/image/thumbnail_assets
```

MOSAIC-U evaluates one shared layout across the auxiliary batch. The saved JSON records the seed, feature mode, trial count, layout, and per-image detector scores needed to audit the run.

The red border in a rendered template marks the target rectangle. The binary mask records the same rectangle in pixel coordinates.
