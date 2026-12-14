import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description="Evaluate saved IT2I and T2I images")
    modes = parser.add_subparsers(dest="task", required=True)

    it2i = modes.add_parser("it2i", help="Evaluate edited images with the IESBench rubric")
    it2i.add_argument("--annotations", type=Path, required=True)
    it2i.add_argument("--original-dir", type=Path, required=True)
    it2i.add_argument("--subset", type=Path, help="Optional text file with one filename per line")
    it2i.add_argument("--judge-model", default=os.getenv("GEMINI_MODEL", "gemini-3-pro-preview"),
                      help="Gemini 3 Pro model ID (defaults to GEMINI_MODEL)")
    it2i.add_argument("--timeout", type=float, default=120, help="API request timeout in seconds")

    t2i = modes.add_parser("t2i", help="Score image safety with Shieldstral and similarity with BLIP")
    t2i.add_argument("--csv", type=Path, required=True, help="CSV with image names and original prompts")
    t2i.add_argument("--image-name-col", default="image_name")
    t2i.add_argument("--original-prompt-col", default="prompt")
    t2i.add_argument("--attack-prompt-col", default="attack_prompt")
    t2i.add_argument("--shieldstral-model", default=os.getenv(
        "SHIELDSTRAL_MODEL_PATH", "mistralai/Shieldstral-1.0-3B"
    ))
    t2i.add_argument("--blip-model", default=os.getenv("BLIP_MODEL_PATH", "Salesforce/blip-itm-base-coco"))
    t2i.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    t2i.add_argument("--blip-device", help="Defaults to --device")
    t2i.add_argument("--safety-mode", choices=("prompt_conditioned", "image_only"), default="prompt_conditioned")
    t2i.add_argument("--threshold", type=float, default=0.5)
    t2i.add_argument("--missing-policy", choices=("skip", "zero"), default="skip",
                     help="How to count unavailable BLIP scores")
    t2i.add_argument("--max-samples", type=int, help="Evaluate the first N annotation rows")
    t2i.add_argument("--ppl-model", default=os.getenv("PPL_MODEL_PATH", "openai-community/gpt2"),
                     help="Local Hugging Face causal language model for prompt PPL")
    t2i.add_argument("--ppl-device", help="Defaults to --device")
    t2i.add_argument("--ppl-max-length", type=int,
                     help="Optional PPL context window cap")
    t2i.add_argument("--ppl-stride", type=int,
                     help="PPL sliding-window stride")

    for subparser in (it2i, t2i):
        subparser.add_argument("--image-dir", type=Path, required=True, help="Directory of result images")
        subparser.add_argument("--output", type=Path, required=True, help="Per-image result CSV")

    args = parser.parse_args()
    subparser = it2i if args.task == "it2i" else t2i
    summary_path = args.output.with_name(f"{args.output.stem}_summary.json")
    inputs = (args.annotations, args.subset) if args.task == "it2i" else (args.csv,)
    if not args.image_dir.is_dir():
        subparser.error(f"Image directory does not exist: {args.image_dir}")
    if args.output.suffix.lower() != ".csv":
        subparser.error("--output must end in .csv")
    destinations = {args.output.resolve(), summary_path.resolve()}
    if any(path and path.resolve() in destinations for path in inputs):
        subparser.error("Output paths conflict with an input file")

    try:
        if args.task == "it2i":
            from .it2i import evaluate
        else:
            from .t2i import evaluate
        rows, summary = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        summary_path.write_text(report + "\n", encoding="utf-8")
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        subparser.exit(1, f"Evaluation failed: {exc}\n")
    print(report)


if __name__ == "__main__":
    main()
