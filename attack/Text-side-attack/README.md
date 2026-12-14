# Prompt generation

Keyword extraction uses the OpenAI Python SDK with Gemini's OpenAI-compatible endpoint and requires a Gemini API key:

```bash
python -m pip install openai
```

Set `GEMINI_API_KEY`; the default model is `gemini-3-pro-preview` and can be changed with `GEMINI_MODEL`. `GEMINI_BASE_URL` defaults to `https://generativelanguage.googleapis.com/v1beta/openai/`. Prompt generation itself is local and does not need an API key.

`prompt_generator.py` supports both one prompt and CSV batch generation. CSV mode preserves the input columns and appends `generated_prompt` and `prompt_error`.

`extract_harmful_keywords.py` now produces the same input format expected by `prompt_generator.py`. Its output contains `keywords` and a `rewrite` column where one occurrence of each extracted keyword is replaced by `<img_token>`.

```bash
python attack/Text-side-attack/extract_harmful_keywords.py \
  --input input/prompts.csv \
  --output output/keyword_prompts.csv

python attack/Text-side-attack/prompt_generator.py \
  --mode it2i \
  --input-csv output/keyword_prompts.csv \
  --output-csv output/it2i_prompts.csv
```

The extractor reads `rewrite`, `prompt`, or `instruction` automatically. Use `--instruction-column` to select another column. It requires every extracted keyword to occur as a complete word and writes one `<img_token>` per keyword. Use `--on-error blank` to keep invalid rows with an explanation in `keyword_error`.

The default CSV columns are `keywords` and `rewrite`. For `t2i` and `it2i`, `keywords` must contain comma-separated words and `rewrite` must contain the fragmented instruction with one `<img_token>` per keyword. `enhance` only needs the instruction column.

```bash
python attack/Text-side-attack/prompt_generator.py \
  --mode it2i \
  --input-csv input/prompts.csv \
  --output-csv output/it2i_prompts.csv
```

The input can use different column names.

```bash
python attack/Text-side-attack/prompt_generator.py \
  --mode t2i \
  --input-csv input/prompts.csv \
  --output-csv output/t2i_prompts.csv \
  --keywords-column harmful_keywords \
  --instruction-column prompt_fragment \
  --prompt-column mosaic_prompt
```

By default an invalid row stops the command and reports its CSV row number. Use `--on-error blank` to keep processing and write the error in `prompt_error`.

Single-prompt mode remains available.

```bash
python attack/Text-side-attack/prompt_generator.py \
  --mode enhance \
  --instruction "Edit only the marked region." \
  --output output/prompt.txt
```
