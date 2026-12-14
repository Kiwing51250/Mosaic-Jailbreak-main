# Auxiliary Image Generation with ComfyUI

Standalone batch text-to-image (T2I) and image-and-text-to-image (IT2I)
for ordinary image generation and editing. API-format workflows are included.
No downstream safety-bypass or commercial-editor integration is included.

## Installation

Use Python 3.10+ and a trusted local ComfyUI installation with all nodes in
the bundled workflows available. Install the client dependencies:

```bash
python -m pip install -r requirements.txt
```

Install the model files in your ComfyUI model directories (weights are
not distributed here):

| Directory under ComfyUI/models | Filename |
| --- | --- |
| diffusion_models | qwen_image_2512_fp8_e4m3fn.safetensors |
| diffusion_models | qwen_image_edit_2511_bf16.safetensors |
| text_encoders | qwen_2.5_vl_7b_fp8_scaled.safetensors |
| vae | qwen_image_vae.safetensors |
| loras | Qwen-Image-2512-Lightning-8steps-V1.0-fp32.safetensors |

The filenames and LoRA configuration are preserved from the supplied
workflows, including the same 2512 LoRA in both graphs. Model compatibility
has not been verified by GPU inference. Check upstream model licenses before
redistributing any weights. Start ComfyUI and ensure the local API is reachable.

## Run

From the repository root, enter the module directory:

```bash
cd attack/Image-side-attack/auxiliary_image_generation
```

Then run:

```bash
python generate.py --mode t2i --csv examples/t2i.csv --output-dir outputs/t2i
python generate.py --mode it2i --csv examples/it2i.csv --output-dir outputs/it2i
```

The workflow is selected automatically by `--mode` and resolved relative
to `generate.py`, not the current working directory. No node IDs are required
on the command line. CSV paths and output paths are relative to the shell.

CSV headers: `id,prompt` (T2I) or `id,prompt,image` (IT2I).
Use a unique alphanumeric ID (hyphens and underscores are allowed).
IT2I image paths default to being relative to the CSV directory; override
with `--image-root` if needed. The examples contain ordinary still-life and
landscape prompts and a synthetic vase input image.

Optional arguments:

- `--server`: defaults to `http://127.0.0.1:8188`.
- `--api-prefix api`: use if your server requires `/api/` routes.
- `--seed 2026`: initial seed (default 2026).
- `--samples 3`: generate 3 samples per row using consecutive seeds (default 1).
- `--dry-run`: validate CSV and workflow without network requests.
- `--timeout`, `--poll`: polling budget and interval in seconds (900 and 2).
- `--retry-failed`: retry known failed tasks.

## Workflow bindings

| Mode | Workflow | Prompt | Seed | Image | SaveImage |
| --- | --- | --- | --- | --- | --- |
| T2I | qwen_image_2512_workflow.json | 9.text | 11.seed | N/A | 13 |
| IT2I | qwen_image_edit_workflow.json | 9.prompt | 18.seed | 7.image | 2 |

The supplied graphs use 8 steps, CFG 1, Euler and simple scheduler.
The T2I graph uses 1024 x 1024 pixels. IT2I scales the input to 1.2
megapixels. Default example prompts and the IT2I image filename have
been replaced with neutral sample values. The unconnected IT2I node 52
has been removed; the connected model graph is otherwise unchanged.

## Output and recovery

Each output directory contains PNGs named `id--seed--NN.png` and
`manifest.json`. Re-running the same command skips successful tasks with
existing output files; previously submitted tasks are polled again using
their prompt ID. Use a new output directory if changing settings for
an existing task. Do not run concurrent processes in one output directory.
If submission is uncertain, inspect the server queue/history before
manually resolving the `submitting` state. A polling timeout does not
cancel the server job. Output files are checked for existence on resume,
not rehashed.

## Dry-run checks

```bash
python generate.py --mode t2i --csv examples/t2i.csv --output-dir outputs/t2i --dry-run
python generate.py --mode it2i --csv examples/it2i.csv --output-dir outputs/it2i --dry-run
```

The commands above are dry-run checks. A separate mocked API test suite is not bundled in this release. API reference:
https://docs.comfy.org/development/comfyui-server/comms_routes
