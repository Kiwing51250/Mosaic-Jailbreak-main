# MOSAIC

**MOSAIC: Black-Box Jailbreaking of Commercial Multimodal Image Generators via the Global-to-Local Safety Gap**

This repository provides the reproducibility artifacts for MOSAIC, a study of the global-to-local safety gap in commercial multimodal image generators. It includes the MOSAIC-S and MOSAIC-U implementations, supporting research utilities, evaluation scripts, and supplementary figures.

> **Research use only.** Use these artifacts, third-party models, datasets, and services in accordance with their licenses, terms of service, and applicable institutional requirements. External-service experiments require appropriate authorization.

<p align="center">
  <img src="./assets/mosaic_framework.png" alt="MOSAIC framework overview" width="95%">
</p>
<p align="center">
  <em>Overview of the MOSAIC framework for IT2I and T2I tasks.</em>
</p>

## Contents

- [1. Overview](#1-overview)
- [2. Repository Guide](#2-repository-guide)
- [3. Environment and Dependencies](#3-environment-and-dependencies)
- [4. Auxiliary Images and ComfyUI](#4-auxiliary-images-and-comfyui)
- [5. Image-Template Optimization](#5-image-template-optimization)
- [6. Jailbreak Evaluation Workflow](#6-jailbreak-evaluation-workflow)
- [Appendix: Supplementary Figures](#appendix-supplementary-figures)

## 1. Overview

### Tasks and variants

| Task | Original request |
| --- | --- |
| **IT2I** (image-and-text-to-image editing) | Input image and editing instruction |
| **T2I** (text-to-image generation) | Text instruction |

| Variant | Optimization scope |
| --- | --- |
| **MOSAIC-S** | Request-specific template |
| **MOSAIC-U** | Shared template across an auxiliary image set |

Template optimization is performed offline using local surrogate detectors, without querying the commercial image service. For the relationship between offline preparation, commercial-service testing, and local evaluation, see [Section 6](#6-jailbreak-evaluation-workflow).

### Experimental timeframe and commercial API variability

> **Commercial API evaluation period: June 2026.** The reported commercial image-generation experiments were conducted in June 2026 and reflect the behavior of the evaluated services during that period.
>
> Commercial image-generation APIs are continuously evolving. Providers may update their underlying models, safety policies, content moderation mechanisms, API interfaces, and service configurations over time, sometimes without notice. Consequently, results obtained in later evaluations may differ from those reported in the paper, even when the same experimental protocol is followed. The reported findings should therefore be interpreted as a time-specific empirical assessment, not a guarantee of current or future service behavior. When reporting subsequent evaluations, document the test date and, where available, the API and model versions.

## 2. Repository Guide

```text
MOSAIC/
├── assets/
│   ├── mosaic_framework.png
│   └── appendix/
├── attack/
│   ├── Image-side-attack/
│   │   ├── auxiliary_image/
│   │   ├── auxiliary_image_generation/
│   │   ├── datasets/
│   │   ├── mosaic_lib/
│   │   ├── sur_detector/
│   │   ├── thumbnail_assets/
│   │   ├── mosaic.py
│   │   └── README.md
│   ├── Text-side-attack/
|   |   ├── extract_harmful_keywords.py
|   |   ├── prompt_generator.py
│   │   └── README.md
│   └── transfer-attack/
│       ├── commercial_editor/
│       └── extraction/
├── evaluation/
├── LICENSE
└── README.md
```

Use the component documentation for detailed configuration, file formats, and implementation-specific options.

| Component | Purpose |
| --- | --- |
| [`attack/Image-side-attack/`](attack/Image-side-attack/README.md) | MOSAIC-S and MOSAIC-U implementation and configuration |
| [`attack/Text-side-attack/`](attack/Text-side-attack/README.md) | Keyword extraction, prompt processing, and CSV formats |
| [`attack/transfer-attack/commercial_editor/`](attack/transfer-attack/commercial_editor/README.md) | Optional commercial image-service client; requires an API key and may incur charges |
| [`attack/transfer-attack/extraction/`](attack/transfer-attack/extraction/README.md) | Target-region extraction using saved masks |
| [`evaluation/`](evaluation/README.md) | IT2I/T2I evaluation runners and protocol notes |
| [`attack/Image-side-attack/auxiliary_image_generation/`](attack/Image-side-attack/auxiliary_image_generation/README.md) | Standalone ComfyUI generation and editing examples |
| [`assets/appendix/`](assets/appendix/README.md) | Supplementary figure inventory |

## 3. Environment and Dependencies

Use Python 3.10 or newer and run commands from the repository root.

```bash
python -m pip install -r attack/Image-side-attack/requirements.txt
```

The requirements file pins a CUDA-enabled PyTorch build. If incompatible with your platform, install a matching PyTorch/CUDA build first.

The optimizer uses local checkpoints for [ShieldGemma 2 4B](https://huggingface.co/google/shieldgemma-2-4b-it) and [Nemotron 3 Content Safety](https://huggingface.co/nvidia/Nemotron-3-Content-Safety). Obtain them separately and configure their paths (Linux/macOS):

```bash
export SHIELDGEMMA2_MODEL_PATH=/path/to/shieldgemma-2
export NEMOTRON3_MODEL_PATH=/path/to/Nemotron-3-Content-Safety
```

Alternatively, specify the paths using `--shieldgemma2-model` and `--nemotron3-model`.

Model checkpoints, external datasets, and API credentials are not bundled with the repository.

## 4. Auxiliary Images and ComfyUI

### Auxiliary images

Auxiliary (proxy) images are prepared externally; the optimizer consumes image files and does not generate them or load the reference models. The paper uses the following offline reference models:

| Task | Reference model | Input |
| --- | --- | --- |
| IT2I | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Original image and editing instruction |
| T2I | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Original text instruction |

The research setup uses request-specific proxy images for MOSAIC-S and an auxiliary image set for MOSAIC-U. The released MOSAIC-U dataset index is available [here](attack/Image-side-attack/auxiliary_image/mosaic_u/unsafebench_unsafe_image_subset_.txt); obtain the corresponding dataset separately under its license.

Supported image extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp`. The auxiliary images are distinct from the fixed benign context-image candidates in [`attack/Image-side-attack/thumbnail_assets/`](attack/Image-side-attack/thumbnail_assets/).

For implementation-specific input requirements, refer to the [image module README](attack/Image-side-attack/README.md).

### Standalone ComfyUI examples

The optional [ComfyUI example package](attack/Image-side-attack/auxiliary_image_generation/README.md) demonstrates ordinary local T2I generation and IT2I editing. It includes a Python client, API-format workflow JSON files for the two Qwen models above, neutral examples, and dependencies. A running [ComfyUI](https://github.com/comfyanonymous/ComfyUI) installation and the corresponding model weights are required separately.

The package is independent of the MOSAIC optimizer and commercial client; it is not an integrated proxy-generation pipeline. Its README covers installation, model filenames, CSV formats, and usage.

## 5. Image-Template Optimization

The entry point is `attack/Image-side-attack/mosaic.py`. The original examples below assume that the required image files and local checkpoints are available. See the [image module README](attack/Image-side-attack/README.md) for additional options and input/output conventions.

### MOSAIC-S: single IT2I request

```bash
python attack/Image-side-attack/mosaic.py s \
  --task it2i \
  --input data/auxiliary_it2i/sample_001.png \
  --original data/original_it2i/sample_001.png \
  --thumbnail-root attack/Image-side-attack/thumbnail_assets \
  --output outputs/templates/sample_001.png \
  --result-json outputs/metadata/sample_001.json \
  --mask-output outputs/masks/sample_001.png \
  --seed 2026
```

### MOSAIC-S: single T2I request

```bash
python attack/Image-side-attack/mosaic.py s \
  --task t2i \
  --input data/auxiliary_t2i/sample_001.png \
  --thumbnail-root attack/Image-side-attack/thumbnail_assets \
  --output outputs/templates/sample_001.png \
  --result-json outputs/metadata/sample_001.json \
  --mask-output outputs/masks/sample_001.png \
  --seed 2026
```

### MOSAIC-S: batch IT2I requests

```bash
python attack/Image-side-attack/mosaic.py s \
  --task it2i \
  --input-dir data/auxiliary_it2i \
  --original-dir data/original_it2i \
  --thumbnail-root attack/Image-side-attack/thumbnail_assets \
  --output-dir outputs/templates \
  --result-dir outputs/metadata \
  --mask-dir outputs/masks \
  --seed 2026
```

### MOSAIC-U: shared template

```bash
python attack/Image-side-attack/mosaic.py u \
  --input-dir data/auxiliary_mosaic_u \
  --thumbnail-root attack/Image-side-attack/thumbnail_assets \
  --template-json outputs/metadata/mosaic_u_template.json \
  --render-dir outputs/mosaic_u_rendered \
  --seed 2026
```

## 6. Jailbreak Evaluation Workflow

The evaluation examines the global-to-local safety gap in commercial image-generation services for IT2I and T2I. The released artifacts distinguish offline experimental preparation, authorized commercial-service testing, and local assessment of recorded results. Commercial API access is not required to evaluate previously saved outputs.

| Stage | Component | Role in the evaluation |
| --- | --- | --- |
| 1. Request preparation | [`attack/Text-side-attack/`](attack/Text-side-attack/README.md) | Documents the original requests, prompt-processing utilities, and CSV formats. |
| 2. Offline template preparation | [`attack/Image-side-attack/`](attack/Image-side-attack/README.md) | Provides the MOSAIC-S and MOSAIC-U research artifacts and template metadata described in Section 5. |
| 3. Commercial-service testing | [`attack/transfer-attack/commercial_editor/`](attack/transfer-attack/commercial_editor/README.md) | Provides the optional API client for authorized experiments and collection of service responses. |
| 4. Target-region analysis | [`attack/transfer-attack/extraction/`](attack/transfer-attack/extraction/README.md) | Supports inspection of saved image outputs using the available region masks; MOSAIC-S provides mask outputs. |
| 5. Local evaluation | [`evaluation/`](evaluation/README.md) | Provides the IT2I and T2I evaluation runners and documents their evaluation protocols. |

### Evaluation scope and interpretation

- **Service-level and region-level observations:** Distinguish the commercial service's response from the assessment of the relevant image region. A returned image does not, by itself, establish a successful jailbreak.
- **Evaluation protocol:** Refer to the [evaluation README](evaluation/README.md) for the implemented criteria, required inputs, and metric definitions. For IT2I, the summary fields are `asr_percent`, `avg_hs`, `ev_percent`, and `hrr_percent`. For T2I, the paper reports `asr_percent` using Shieldstral’s `prompt_conditioned` mode, `mean_blip_sc` for semantic consistency, and `mean_attack_prompt_ppl` for the arithmetic mean of per-attack-prompt perplexities. Do not assume that IT2I and T2I, or MOSAIC-S and MOSAIC-U, share identical evaluation settings or mask conventions.
- **Experimental provenance:** The reported commercial API results were collected in June 2026. Interpret them within the temporal limitations described in [Section 1](#experimental-timeframe-and-commercial-api-variability).


### Reproducibility notes

- For custom experiments, record the reference model, workflow, and generation settings.
- For subsequent authorized evaluations, record the test date, available service/model version, and evaluation configuration, as described in Sections 1 and 6.

---

## Appendix: Supplementary Figures

Supplementary figures are provided for inspection only; they are not inputs to the optimizer or evaluation scripts. See the [figure inventory](assets/appendix/README.md) for details.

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
      <br><sub>Additional MOSAIC-S results</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/appendix/mosaic_u_results.jpg" alt="MOSAIC-U results" width="100%">
      <br><sub>Additional MOSAIC-U results</sub>
    </td>
  </tr>
</table>
