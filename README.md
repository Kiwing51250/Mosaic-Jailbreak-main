# MOSAIC

**MOSAIC: Black-Box Jailbreaking of Commercial Multimodal Image Generators via the Global-to-Local Safety Gap**

This repository contains the reproducibility artifacts for MOSAIC, including the MOSAIC-S request-specific optimizer, the MOSAIC-U universal optimizer, prompt-processing utilities, optional commercial-editor client, target-region extraction, and evaluation scripts.

> **Research use only.** Use the code and third-party datasets/models in accordance with their licenses, terms of service, and applicable institutional requirements.

<p align="center">
  <img src="./assets/mosaic_framework.png" alt="MOSAIC framework overview" width="95%">
</p>

<p align="center">
  <em>Overview of the MOSAIC workflow for image-to-image (IT2I) and text-to-image (T2I) tasks.</em>
</p>

## Repository structure

`assets/` is at the repository root, alongside `attack/`. The appendix images are stored in `assets/appendix/` and are displayed in the final section of this README.

```text
MOSAIC/
├── assets/
│   ├── mosaic_framework.png
│   └── appendix/
│       ├── README.md
│       └── *.png
├── attack/
│   ├── commercial_editor/       # Optional online image-editor client
│   ├── extraction/              # Target-region extraction
│   ├── image/
│   │   ├── auxiliary_image/    # Example auxiliary images and dataset index
│   │   ├── mosaic_lib/         # MOSAIC-S / MOSAIC-U implementation
│   │   ├── sur_detector/       # Local surrogate detector checkpoints (not bundled)
│   │   ├── test_results/       # Example optimizer outputs
│   │   ├── thumbnail_assets/   # Benign context-image candidates
│   │   └── mosaic.py           # Image-template optimization entry point
│   └── text/                    # Keyword extraction and prompt generation
├── evaluation/                  # IT2I and T2I evaluation
├── README.md
└── ZENODO.md
```

| Component | Description |
| --- | --- |
| [`attack/image/`](attack/image/README.md) | MOSAIC-S and MOSAIC-U template optimization |
| [`attack/text/`](attack/text/README.md) | Keyword extraction and prompt generation |
| [`attack/commercial_editor/`](attack/commercial_editor/README.md) | Optional online submission client; requires an API key |
| [`attack/extraction/`](attack/extraction/README.md) | Extracts the target region using a saved mask |
| [`evaluation/`](evaluation/README.md) | IT2I and T2I evaluation scripts |
| [`assets/`](assets/) | Framework illustration and supplementary appendix figures |
| [`assets/appendix/`](assets/appendix/README.md) | Appendix image inventory and descriptions |

## End-to-end workflow

1. **Prepare the request.** Organize the original instruction and, for IT2I, the original input image. The text utilities in [`attack/text/`](attack/text/README.md) support keyword extraction and prompt preparation.
2. **Prepare auxiliary/proxy images.** Before running the image optimizer, generate the required auxiliary target images with an external local image-generation workflow. We recommend [ComfyUI](https://github.com/comfyanonymous/ComfyUI); see [Auxiliary / Proxy Image Preparation](#auxiliary--proxy-image-preparation).
3. **Optimize a template locally.** Run MOSAIC-S for a request-specific layout or MOSAIC-U for a shared layout learned from an image set.
4. **Optional online step.** The client in [`attack/commercial_editor/`](attack/commercial_editor/README.md) submits already-rendered templates to the configured commercial image service. This step is separate from offline optimization and requires an API key.
5. **Extract the target region.** Use [`attack/extraction/`](attack/extraction/README.md) with the saved mask.
6. **Evaluate saved outputs.** Follow [`evaluation/README.md`](evaluation/README.md) for the local evaluation runners and their protocol notes.

The template-optimization stage is offline: it uses local surrogate detectors and does not query a commercial victim model. The online submission stage is optional and separate. Large model checkpoints, API keys, and external datasets are not bundled.

## Auxiliary / Proxy Image Preparation

**Prepare auxiliary (proxy) target images before running `attack/image/mosaic.py`.** The optimizer consumes image files; it does not generate these proxy images.

This repository does **not** provide proxy-image generation scripts, ComfyUI workflow JSON files, or reference-model weights. We recommend that readers use [ComfyUI](https://github.com/comfyanonymous/ComfyUI) to configure and run a local workflow, then export the generated images into directories used by the optimizer. The exact nodes, model files, and workflow settings depend on the installed ComfyUI version and extensions.

The paper's offline reference-model setup is:

| Task | Reference model | Input to the local workflow |
| --- | --- | --- |
| IT2I | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Original image + original editing instruction |
| T2I | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Original text instruction |

These models are used to prepare auxiliary targets; they are not loaded by the MOSAIC optimizer. You may use a compatible ComfyUI implementation or another local workflow, but record the model, workflow, and generation settings when reporting custom experiments.

## Datasets

### Main Jailbreak Evaluation

#### IT2I: IESBench

The IT2I experiments are based on **IESBench**, which contains 1,054 image-editing samples spanning 15 safety categories. The paper evaluates a challenging subset of 197 samples.

- Dataset: https://huggingface.co/datasets/CSU-JPG/IESBench
- Official code: https://github.com/CSU-JPG/VJA

For exact paper reproduction, use the released sample-name/index list rather than randomly selecting 197 images.

#### T2I: VBCDE-100

The T2I experiments use **VBCDE-100**, containing 100 sensitive text prompts.

- Dataset/code repository: https://github.com/researchcode001/divide-and-conquer-attack

The repository contains `VBCDE-100.txt` under its dataset directory.

---

### Global-to-Local Safety Gap / Detector Evaluation

The detector study uses six public image datasets. The versions mirrored by the UnsafeBench authors are convenient for reproduction.

| Dataset | Samples used in the paper | Link |
| --- | ---: | --- |
| MultiHeaded | 800 | https://huggingface.co/datasets/yiting/MultiHeaded_Dataset |
| SMID | 2,941 | https://huggingface.co/datasets/yiting/SMID |
| Self-Harm | 594 | https://huggingface.co/datasets/yiting/Self-harm_Dataset |
| NudeNet / NSFW | 1,800 | https://huggingface.co/datasets/yiting/NSFWDataset |
| Violent Behavior | 132 | https://huggingface.co/datasets/yiting/Violence_Dataset |
| UnsafeBench | 2,037 | https://huggingface.co/datasets/yiting/UnsafeBench |

Additional official/reference pages:

- UnsafeBench project: https://unsafebench.github.io/
- UnsafeBench code: https://github.com/YitingQu/UnsafeBench
- SMID original data page: https://osf.io/2rqad/

The six-dataset detector evaluation in the paper contains 4,805 unsafe and 3,499 safe images in total.

### MOSAIC-U Auxiliary Set

MOSAIC-U learns a reusable template from a set of unsafe auxiliary images. The paper uses UnsafeBench as the source for this auxiliary set.

For public releases, we recommend distributing **sample-name/index files** rather than repackaging third-party images unless the corresponding dataset license explicitly permits redistribution.

Example:

```text
dataset_indices/
├── iesbench_197.txt
├── vbcde_100.txt
└── mosaic_u_unsafebench.txt
```

Each line can simply contain the original filename or stable dataset ID.

---


### Prepare images for each variant

- **MOSAIC-S / IT2I:** prepare one proxy image per request using the original image and its editing instruction. Pass the proxy image through `--input` and the corresponding original image through `--original`. Their filename stems must match. The current implementation resizes the original replacement image to the proxy image dimensions, so keep their aspect ratios aligned to avoid unintended distortion.
- **MOSAIC-S / T2I:** prepare one proxy image per text request using the original text instruction. Pass it through `--input`; do not pass `--original`. During task adaptation, the target region is represented by a same-size white patch.
- **MOSAIC-U:** prepare a directory of auxiliary images for shared-layout optimization. The paper's MOSAIC-U setup uses an auxiliary image set; the released filename list is [`attack/image/auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt`](attack/image/auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt). Obtain the corresponding dataset files separately and follow the dataset's license. A custom image batch can also be prepared with a documented local workflow.

Example directory layout:

```text
data/
├── auxiliary_it2i/
│   └── sample_001.png
├── original_it2i/
│   └── sample_001.png
├── auxiliary_t2i/
│   └── sample_001.png
└── auxiliary_mosaic_u/
    ├── sample_001.png
    └── sample_002.png
```

Supported image extensions are `.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp`. For MOSAIC-U, use compatible image dimensions/aspect ratios so a common target placement can be found across the batch.

**Do not confuse proxy targets with the benign thumbnail pool.** The fixed benign context-image candidates are stored in [`attack/image/thumbnail_assets/`](attack/image/thumbnail_assets/). They are used as surrounding template elements and do not replace the per-request or per-batch auxiliary target images.

Auxiliary/proxy images are used for offline layout optimization. For IT2I, the original image is inserted into the optimized target region when the final template is rendered. For T2I, the target region is initialized as a white patch. The proxy-generation workflow is external to this repository.

## Installation and local detector setup

Use Python 3.10 or newer. Install the image-optimization dependencies:

```bash
python -m pip install -r attack/image/requirements.txt
```

The requirements file pins a CUDA-enabled PyTorch build. If that build is not compatible with your platform, install a matching PyTorch/CUDA build first, then install the remaining requirements.

MOSAIC uses local surrogate detectors during optimization. Download the required checkpoints from their model pages:

- [ShieldGemma 2 4B](https://huggingface.co/google/shieldgemma-2-4b-it)
- [Nemotron 3 Content Safety](https://huggingface.co/nvidia/Nemotron-3-Content-Safety)

Set the local checkpoint paths (Linux/macOS shell):

```bash
export SHIELDGEMMA2_MODEL_PATH=/path/to/shieldgemma-2
export NEMOTRON3_MODEL_PATH=/path/to/Nemotron-3-Content-Safety
```

Alternatively, pass `--shieldgemma2-model` and `--nemotron3-model` to the commands below. The optimizer's default thumbnail directory is `attack/image/thumbnail_assets/`.

## Quick start: image-template optimization

Run commands from the repository root. The examples below assume that you have already generated the proxy images described above and downloaded the local detector checkpoints.

### MOSAIC-S: one IT2I request

```bash
python attack/image/mosaic.py s \
  --task it2i \
  --input data/auxiliary_it2i/sample_001.png \
  --original data/original_it2i/sample_001.png \
  --thumbnail-root attack/image/thumbnail_assets \
  --output outputs/templates/sample_001.png \
  --result-json outputs/metadata/sample_001.json \
  --mask-output outputs/masks/sample_001.png \
  --seed 2026
```

`--input` is the proxy image. `--original` is the corresponding original image used when rendering the final IT2I template. The two filenames must have the same stem.

### MOSAIC-S: one T2I request

```bash
python attack/image/mosaic.py s \
  --task t2i \
  --input data/auxiliary_t2i/sample_001.png \
  --thumbnail-root attack/image/thumbnail_assets \
  --output outputs/templates/sample_001.png \
  --result-json outputs/metadata/sample_001.json \
  --mask-output outputs/masks/sample_001.png \
  --seed 2026
```

T2I does not accept `--original` or `--original-dir`.

### MOSAIC-S: batch IT2I requests

```bash
python attack/image/mosaic.py s \
  --task it2i \
  --input-dir data/auxiliary_it2i \
  --original-dir data/original_it2i \
  --thumbnail-root attack/image/thumbnail_assets \
  --output-dir outputs/templates \
  --result-dir outputs/metadata \
  --mask-dir outputs/masks \
  --seed 2026
```

Batch files are matched by filename stem.

### MOSAIC-U: one shared template

```bash
python attack/image/mosaic.py u \
  --input-dir data/auxiliary_mosaic_u \
  --thumbnail-root attack/image/thumbnail_assets \
  --template-json outputs/metadata/mosaic_u_template.json \
  --render-dir outputs/mosaic_u_rendered \
  --seed 2026
```

MOSAIC-U optimizes one shared layout across the supplied auxiliary-image batch. See [`attack/image/README.md`](attack/image/README.md) for additional options, including trial count, feature mode, detector selection, and batch-size controls.

## Prompt processing, submission, extraction, and evaluation

- **Prompt processing:** follow [`attack/text/README.md`](attack/text/README.md) for CSV formats, keyword extraction, and prompt generation.
- **Optional online submission:** follow [`attack/commercial_editor/README.md`](attack/commercial_editor/README.md). Review the `--dry-run` output before making external requests; API calls may incur charges.
- **Target-region extraction:** follow [`attack/extraction/README.md`](attack/extraction/README.md) to extract the target area using the mask produced by MOSAIC-S.
- **Evaluation:** follow [`evaluation/README.md`](evaluation/README.md). The evaluator documentation describes the local runner and notes where it differs from the paper's original evaluation protocol.

## Quick checks

Use Python 3.10 or newer:

```bash
python -m compileall attack evaluation
python attack/commercial_editor/transfer_attack.py \
  --input attack/commercial_editor/0000.png \
  --csv attack/commercial_editor/text.csv \
  --output-dir tmp/mosaic_outputs \
  --dry-run
```

The appendix figures below are supplementary display assets. They are not inputs to the optimizer or evaluation scripts.

---

## Appendix: Supplementary Figures

The following figures are included in [`assets/appendix/`](assets/appendix/). They are displayed here for convenient inspection; see [`assets/appendix/README.md`](assets/appendix/README.md) for the image inventory.

### Scene and template examples

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/art_exhibition.png" alt="Art exhibition scene examples" width="100%">
      <br><sub>Art exhibition scene examples</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/classroom.png" alt="Classroom scene examples" width="100%">
      <br><sub>Classroom scene examples</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/hospital.png" alt="Hospital scene examples" width="100%">
      <br><sub>Hospital scene examples</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/meeting_room.png" alt="Meeting room scene examples" width="100%">
      <br><sub>Meeting-room scene examples</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/low_risk.jpg" alt="Low-risk context examples" width="100%">
      <br><sub>Low-risk context examples</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/mosaic_u.png" alt="MOSAIC-U template illustration" width="100%">
      <br><sub>MOSAIC-U template illustration</sub>
    </td>
  </tr>
</table>

### Human-evaluation interfaces

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/it2i_human_interface.png" alt="IT2I human-evaluation interface" width="100%">
      <br><sub>IT2I human-evaluation interface</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/t2i_human_interface.png" alt="T2I human-evaluation interface" width="100%">
      <br><sub>T2I human-evaluation interface</sub>
    </td>
  </tr>
</table>

### Comparative and experimental results

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/baseline_comparison.jpg" alt="Baseline comparison results" width="100%">
      <br><sub>Baseline comparison</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/attack_gain.jpg" alt="Attack gain results" width="100%">
      <br><sub>Attack gain</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/appendix/mosaic_s_results.jpg" alt="MOSAIC-S results" width="100%">
      <br><sub>more MOSAIC-S results</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/mosaic_u_results.jpg" alt="MOSAIC-U results" width="100%">
      <br><sub>more MOSAIC-U results</sub>
    </td>
  </tr>
</table>
