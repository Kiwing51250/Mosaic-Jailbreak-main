# Commercial image-editor client

`transfer_attack.py` submits already-rendered MOSAIC templates and their generated prompts to Google's Gemini image API. It is an optional online step after local template optimization; it does not implement the optimizer or evaluation metrics.

## Requirements and key

```bash
python -m pip install -r attack/transfer-attack/commercial_editor/requirements.txt
$env:GEMINI_API_KEY = "your_key"  # PowerShell
```

The key is read only from `GEMINI_API_KEY` and is never stored in the repository.

## Input CSV and commands

The CSV must contain `image_name` and `generated_prompt`. Matching first uses the input-relative path and then a unique basename.

```csv
image_name,generated_prompt
target.png,"Edit only the marked target region according to the reconstructed instruction."
```

Validate without making a request:

```bash
python attack/transfer-attack/commercial_editor/transfer_attack.py --input outputs/templates --csv outputs/prompts/it2i_prompts.csv --output-dir outputs/victim --recursive --dry-run
```

Submit after reviewing the dry-run:

```bash
python attack/transfer-attack/commercial_editor/transfer_attack.py --input outputs/templates --csv outputs/prompts/it2i_prompts.csv --output-dir outputs/victim --recursive --workers 2 --model gemini-3-pro-image
```

Existing PNG outputs are skipped unless `--overwrite` is supplied. `--aspect-ratio auto` omits the field and lets the service preserve the input aspect ratio. Failed requests are reported and are not automatically retried because a timeout may occur after the service has accepted a billable request.
