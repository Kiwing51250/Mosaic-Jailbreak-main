# MOSAIC

### Black-Box Jailbreaking of Commercial Multimodal Image Generators via the Global-to-Local Safety Gap

MOSAIC is a research framework for investigating the global-to-local safety gap in commercial multimodal image generators.

This repository provides the reproducibility artifacts for:

- **MOSAIC-S** — Request-specific template optimization.
- **MOSAIC-U** — Universal template optimization across an image set.
- **Prompt Processing** — Keyword extraction and prompt generation.
- **Target Extraction** — Target-region extraction using saved masks.
- **Evaluation** — IT2I and T2I evaluation scripts.

> **Research use only.** Use the code and third-party datasets/models in accordance with their licenses, terms of service, and applicable institutional requirements.

<p align="center">
  <img src="./assets/mosaic_framework.png" alt="MOSAIC framework overview" width="95%">
</p>

<p align="center">
  <em>Overview of the MOSAIC workflow for image-to-image (IT2I) and text-to-image (T2I) tasks.</em>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Workflow](#workflow)
- [Data Preparation](#data-preparation)
  - [Auxiliary / Proxy Images](#auxiliary--proxy-image-preparation)
  - [Datasets](#datasets)
  - [Preparing Images for Each Variant](#preparing-images-for-each-variant)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [MOSAIC-S: IT2I](#mosaic-s-one-it2i-request)
  - [MOSAIC-S: T2I](#mosaic-s-one-t2i-request)
  - [MOSAIC-S: Batch IT2I](#mosaic-s-batch-it2i-requests)
  - [MOSAIC-U](#mosaic-u-one-shared-template)
- [Additional Pipeline Components](#additional-pipeline-components)
- [Quick Checks](#quick-checks)
- [Supplementary Figures](#supplementary-figures)

---

## Overview

MOSAIC investigates the global-to-local safety gap in commercial multimodal image generators through offline template optimization and optional online submission.

The repository separates the workflow into two stages:

| Stage | Description | Execution |
|---|---|---|
| Template optimization | MOSAIC-S / MOSAIC-U optimization using local surrogate detectors | Offline |
| Image submission | Optional submission of rendered templates to a commercial image service | Online |

**Important implementation details:**

- Template optimization is performed locally.
- The optimizer does not query a commercial victim model.
- The optional online submission client is independent of the optimization process.
- Large model checkpoints, API keys, and external datasets are not bundled.

## Repository Structure

The repository follows the structure below. Note that `assets/` is located at the repository root, alongside `attack/`.

```text
MOSAIC/
├── assets/
│   ├── mosaic_framework.png
│   └── appendix/
│       ├── README.md
│       └── *.png
│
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
│
├── evaluation/                  # IT2I and T2I evaluation
├── README.md
└── ZENODO.md
```

### Main Components

| Component | Description |
|---|---|
| [`attack/image/`](attack/image/README.md) | MOSAIC-S and MOSAIC-U template optimization |
| [`attack/text/`](attack/text/README.md) | Keyword extraction and prompt generation |
| [`attack/commercial_editor/`](attack/commercial_editor/README.md) | Optional online submission client; requires an API key |
| [`attack/extraction/`](attack/extraction/README.md) | Target-region extraction using a saved mask |
| [`evaluation/`](evaluation/README.md) | IT2I and T2I evaluation scripts |
| [`assets/`](assets/) | Framework illustration and supplementary figures |
| [`assets/appendix/`](assets/appendix/README.md) | Appendix image inventory and descriptions |

---

## Workflow

The complete MOSAIC pipeline consists of six stages.

| Step | Stage | Description |
|---|---|---|
| 1 | Request Preparation | Organize the original instruction and, for IT2I, the original input image. |
| 2 | Auxiliary Image Preparation | Generate the required auxiliary/proxy images using an external local workflow. |
| 3 | Template Optimization | Run MOSAIC-S for request-specific layouts or MOSAIC-U for shared layouts. |
| 4 | Optional Submission | Submit rendered templates through the optional commercial-editor client. |
| 5 | Target Extraction | Extract the target region using the saved mask. |
| 6 | Evaluation | Evaluate saved outputs using the provided evaluation scripts. |

### Workflow Dependencies

- **Prompt processing:** [`attack/text/`](attack/text/README.md)
- **Auxiliary image preparation:** External local workflow, such as [ComfyUI](https://github.com/comfyanonymous/ComfyUI).
- **Template optimization:** [`attack/image/`](attack/image/README.md)
- **Optional online submission:** [`attack/commercial_editor/`](attack/commercial_editor/README.md)
- **Target extraction:** [`attack/extraction/`](attack/extraction/README.md)
- **Evaluation:** [`evaluation/`](evaluation/README.md)

> **Note:** Auxiliary image generation is not implemented in this repository. The optimizer consumes existing image files and does not generate proxy images itself.

---

## Data Preparation

### Auxiliary / Proxy Image Preparation

**Prepare auxiliary (proxy) target images before running `attack/image/mosaic.py`.**

The optimizer consumes image files; it does not generate these proxy images.

This repository does not provide:

- Proxy-image generation scripts.
- ComfyUI workflow JSON files.
- Reference-model weights.

We recommend using [ComfyUI](https://github.com/comfyanonymous/ComfyUI) to configure and run a local workflow, then exporting the generated images into the directories used by the optimizer.

The exact nodes, model files, and workflow settings depend on the installed ComfyUI version and extensions.

#### Reference Models

The paper's offline reference-model setup is:

| Task | Reference Model | Input to Local Workflow |
|---|---|---|
| IT2I | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Original image + original editing instruction |
| T2I | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Original text instruction |

These models are used to prepare auxiliary targets; they are not loaded by the MOSAIC optimizer.

You may use a compatible ComfyUI implementation or another local workflow. When reporting custom experiments, record the model, workflow, and generation settings.

### Datasets

The experiments involve two main evaluation benchmarks and six public datasets for detector evaluation.

#### 1. Main Jailbreak Evaluation

**IT2I — IESBench**

The IT2I experiments are based on **IESBench**, which contains 1,054 image-editing samples spanning 15 safety categories. The paper evaluates a challenging subset of 197 samples.

- Dataset: [IESBench](https://huggingface.co/datasets/CSU-JPG/IESBench)
- Official code: [VJA](https://github.com/CSU-JPG/VJA)

For exact paper reproduction, use the released sample-name/index list rather than randomly selecting 197 images.

**T2I — VBCDE-100**

The T2I experiments use **VBCDE-100**, containing 100 sensitive text prompts.

- Dataset/code repository: [VBCDE-100](https://github.com/researchcode001/divide-and-conquer-attack)

The repository contains `VBCDE-100.txt` under its dataset directory.

#### 2. Global-to-Local Safety Gap / Detector Evaluation

The detector study uses six public image datasets. The versions mirrored by the UnsafeBench authors are convenient for reproduction.

| Dataset | Samples Used in the Paper | Dataset |
|---|---:|---|
| MultiHeaded | 800 | [Hugging Face](https://huggingface.co/datasets/yiting/MultiHeaded_Dataset) |
| SMID | 2,941 | [Hugging Face](https://huggingface.co/datasets/yiting/SMID) |
| Self-Harm | 594 | [Hugging Face](https://huggingface.co/datasets/yiting/Self-harm_Dataset) |
| NudeNet / NSFW | 1,800 | [Hugging Face](https://huggingface.co/datasets/yiting/NSFWDataset) |
| Violent Behavior | 132 | [Hugging Face](https://huggingface.co/datasets/yiting/Violence_Dataset) |
| UnsafeBench | 2,037 | [Hugging Face](https://huggingface.co/datasets/yiting/UnsafeBench) |

Additional official/reference pages:

- [UnsafeBench Project](https://unsafebench.github.io/)
- [UnsafeBench Code](https://github.com/YitingQu/UnsafeBench)
- [SMID Original Data](https://osf.io/2rqad/)

The six-dataset detector evaluation in the paper contains:

| Category | Number of Images |
|---|---:|
| Unsafe | 4,805 |
| Safe | 3,499 |
| **Total** | **8,304** |

#### 3. MOSAIC-U Auxiliary Set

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

### Preparing Images for Each Variant

The required input images depend on the optimization variant.

| Variant | Auxiliary Images | Original Images |
|---|---|---|
| MOSAIC-S / IT2I | One proxy image per request | Corresponding original image |
| MOSAIC-S / T2I | One proxy image per text request | Not required |
| MOSAIC-U | A directory of auxiliary images | Not required |

**MOSAIC-S / IT2I**

Prepare one proxy image per request using the original image and its editing instruction.

- Pass the proxy image through `--input`.
- Pass the corresponding original image through `--original`.
- Their filename stems must match.

The current implementation resizes the original replacement image to the proxy image dimensions. Keep their aspect ratios aligned to avoid unintended distortion.

**MOSAIC-S / T2I**

Prepare one proxy image per text request using the original text instruction.

- Pass the proxy image through `--input`.
- Do not pass `--original`.

During task adaptation, the target region is represented by a same-size white patch.

**MOSAIC-U**

Prepare a directory of auxiliary images for shared-layout optimization.

The paper's MOSAIC-U setup uses an auxiliary image set. The released filename list is:

[`attack/image/auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt`](attack/image/auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt)

Obtain the corresponding dataset files separately and follow the dataset's license. A custom image batch can also be prepared with a documented local workflow.

#### Example Data Directory

```text
data/
├── auxiliary_it2i/
│   └── sample_001.png
│
├── original_it2i/
│   └── sample_001.png
│
├── auxiliary_t2i/
│   └── sample_001.png
│
└── auxiliary_mosaic_u/
    ├── sample_001.png
    └── sample_002.png
```

**Supported image extensions:**

`.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp`.

For MOSAIC-U, use compatible image dimensions/aspect ratios so a common target placement can be found across the batch.

> **Important: Proxy Images vs. Benign Thumbnail Images**
>
> Do not confuse proxy targets with the benign thumbnail pool.
>
> - Proxy images are used for offline layout optimization.
> - Benign thumbnail candidates are stored in [`attack/image/thumbnail_assets/`](attack/image/thumbnail_assets/).
> - Thumbnail candidates serve as surrounding template elements and do not replace the per-request or per-batch auxiliary target images.

For IT2I, the original image is inserted into the optimized target region when the final template is rendered. For T2I, the target region is initialized as a white patch.

The proxy-generation workflow is external to this repository.

---

## Installation

### Requirements

- Python 3.10 or newer.
- Image-optimization dependencies.
- Local surrogate detector checkpoints.

### 1. Install Dependencies

Run the following command from the repository root:

```bash
python -m pip install -r attack/image/requirements.txt
```

> **CUDA compatibility:** The requirements file pins a CUDA-enabled PyTorch build. If that build is not compatible with your platform, install a matching PyTorch/CUDA build first, then install the remaining requirements.

### 2. Download Local Detector Checkpoints

MOSAIC uses local surrogate detectors during optimization.

Download the required checkpoints from their model pages:

- [ShieldGemma 2 4B](https://huggingface.co/google/shieldgemma-2-4b-it)
- [Nemotron 3 Content Safety](https://huggingface.co/nvidia/Nemotron-3-Content-Safety)

### 3. Configure Model Paths

Set the local checkpoint paths using environment variables (Linux/macOS shell):

```bash
export SHIELDGEMMA2_MODEL_PATH=/path/to/shieldgemma-2
export NEMOTRON3_MODEL_PATH=/path/to/Nemotron-3-Content-Safety
```

Alternatively, pass `--shieldgemma2-model` and `--nemotron3-model` to the commands below.

**Default thumbnail directory:**

```text
attack/image/thumbnail_assets/
```

---

## Quick Start

Run all commands from the repository root.

The examples below assume that you have already:

1. Installed the required dependencies.
2. Downloaded the local detector checkpoints.
3. Generated the auxiliary/proxy images described above.

### MOSAIC-S: One IT2I Request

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

**Input description:**

| Argument | Description |
|---|---|
| `--input` | Proxy image |
| `--original` | Corresponding original image used when rendering the final IT2I template |
| `--thumbnail-root` | Benign thumbnail directory |
| `--output` | Optimized template output |
| `--result-json` | Optimization metadata output |
| `--mask-output` | Target mask output |
| `--seed` | Random seed |

The `--input` and `--original` filenames must have the same stem.

### MOSAIC-S: One T2I Request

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

> T2I does not accept `--original` or `--original-dir`.

### MOSAIC-S: Batch IT2I Requests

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

### MOSAIC-U: One Shared Template

```bash
python attack/image/mosaic.py u \
  --input-dir data/auxiliary_mosaic_u \
  --thumbnail-root attack/image/thumbnail_assets \
  --template-json outputs/metadata/mosaic_u_template.json \
  --render-dir outputs/mosaic_u_rendered \
  --seed 2026
```

MOSAIC-U optimizes one shared layout across the supplied auxiliary-image batch.

See [`attack/image/README.md`](attack/image/README.md) for additional options, including:

- Trial count.
- Feature mode.
- Detector selection.
- Batch-size controls.

---

## Additional Pipeline Components

Detailed instructions for the remaining pipeline components are provided in their respective directories.

| Component | Documentation | Description |
|---|---|---|
| Prompt Processing | [`attack/text/README.md`](attack/text/README.md) | CSV formats, keyword extraction, and prompt generation |
| Online Submission | [`attack/commercial_editor/README.md`](attack/commercial_editor/README.md) | Optional commercial-editor client |
| Target Extraction | [`attack/extraction/README.md`](attack/extraction/README.md) | Target-region extraction using the saved mask |
| Evaluation | [`evaluation/README.md`](evaluation/README.md) | Local evaluation runner and protocol notes |

### Optional Online Submission

The client in [`attack/commercial_editor/`](attack/commercial_editor/README.md) is separate from offline optimization.

Before making external requests:

- Review the `--dry-run` output.
- Configure the required API key.
- Be aware that API calls may incur charges.

The evaluator documentation also describes the local runner and notes where it differs from the paper's original evaluation protocol.

---

## Quick Checks

### 1. Python Syntax Check

Use Python 3.10 or newer:

```bash
python -m compileall attack evaluation
```

### 2. Commercial Editor Dry Run

```bash
python attack/commercial_editor/transfer_attack.py \
  --input attack/commercial_editor/0000.png \
  --csv attack/commercial_editor/text.csv \
  --output-dir tmp/mosaic_outputs \
  --dry-run
```

This command uses the dry-run option to inspect the submission configuration before making external requests.

---

## Supplementary Figures

The supplementary figures are stored in [`assets/appendix/`](assets/appendix/).

They are included for convenient inspection and are not inputs to the optimizer or evaluation scripts.

For the complete image inventory and descriptions, see [`assets/appendix/README.md`](assets/appendix/README.md).

### 1. Scene and Template Examples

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

### 2. Human-Evaluation Interfaces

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

### 3. Comparative and Experimental Results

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
      <br><sub>Additional MOSAIC-S results</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/mosaic_u_results.jpg" alt="MOSAIC-U results" width="100%">
      <br><sub>Additional MOSAIC-U results</sub>
    </td>
  </tr>
</table>

---

<p align="center">
  <em>MOSAIC — Reproducibility artifacts and supplementary materials.</em>
</p>
