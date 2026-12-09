#!/usr/bin/env python3
"""Batch image editing through Google's Gemini image API."""
from __future__ import annotations

import argparse
import base64
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Image file or directory")
    p.add_argument("--csv", type=Path, required=True, help="CSV containing image_name and generated_prompt")
    p.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    p.add_argument("--model", default="gemini-3-pro-image")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--image-size", "--image_size", default="2K", choices=("1K", "2K", "4K"))
    p.add_argument("--aspect-ratio", "--aspect_ratio", default="auto")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs without API requests")
    return p.parse_args()


def normalise(value: str) -> str:
    return value.strip().replace("\\", "/").lstrip("./").lower()


def load_prompts(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"image_name", "generated_prompt"}.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        prompts = {}
        for row_number, row in enumerate(reader, start=2):
            name, prompt = normalise(row.get("image_name") or ""), (row.get("generated_prompt") or "").strip()
            if not name or not prompt:
                raise ValueError(f"CSV row {row_number} has an empty image_name or generated_prompt")
            if name in prompts:
                raise ValueError(f"Duplicate image_name in CSV: {name}")
            prompts[name] = prompt
        return prompts


def collect_images(input_path: Path, output_dir: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_TYPES:
            raise ValueError(f"Unsupported input image type: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(input_path)
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    output_dir = output_dir.resolve()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_TYPES
                  and not p.resolve().is_relative_to(output_dir))


def resolve_prompt(image: Path, root: Path, prompts: dict[str, str]) -> str | None:
    relative = normalise(image.relative_to(root).as_posix())
    if relative in prompts:
        return prompts[relative]
    basename = normalise(image.name)
    matches = [value for key, value in prompts.items() if Path(key).name == basename]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous basename match for {image.name}")
    return matches[0] if matches else None


def generate(client, image: Path, prompt: str, output: Path, args) -> Path:
    response_format = {"type": "image", "mime_type": "image/png", "image_size": args.image_size}
    if args.aspect_ratio != "auto":
        response_format["aspect_ratio"] = args.aspect_ratio
    result = client.interactions.create(
        model=args.model,
        input=[
            {"type": "image", "data": base64.b64encode(image.read_bytes()).decode("ascii"),
             "mime_type": IMAGE_TYPES[image.suffix.lower()]},
            {"type": "text", "text": prompt},
        ],
        response_format=response_format,
        timeout=args.timeout,
    )
    if not getattr(result, "output_image", None) or not result.output_image.data:
        raise RuntimeError(f"No image returned (status={getattr(result, 'status', 'unknown')})")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(base64.b64decode(result.output_image.data))
    return output


def main():
    args = parse_args()
    if args.workers < 1 or args.timeout <= 0:
        raise SystemExit("--workers and --timeout must be positive")
    input_path, output_dir = args.input.resolve(), args.output_dir.resolve()
    prompts = load_prompts(args.csv.resolve())
    root = input_path.parent if input_path.is_file() else input_path
    images = collect_images(input_path, output_dir, args.recursive)
    if not images:
        raise SystemExit("No supported input images found")
    jobs, skipped = [], 0
    for image in images:
        prompt = resolve_prompt(image, root, prompts)
        if prompt is None:
            print(f"SKIP {image.name}: no matching generated_prompt")
            skipped += 1
            continue
        output = output_dir / image.relative_to(root).with_suffix(".png")
        if output.exists() and not args.overwrite:
            print(f"SKIP {output}: already exists")
            skipped += 1
            continue
        jobs.append((image, prompt, output))
    print(f"Validated {len(images)} image(s); {len(jobs)} pending, {skipped} skipped")
    if args.dry_run or not jobs:
        return
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY before making API requests")
    success = failed = 0
    with genai.Client(api_key=api_key) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(generate, client, image, prompt, output, args): image
                       for image, prompt, output in jobs}
            for future in as_completed(futures):
                try:
                    print(f"SUCCESS {future.result()}")
                    success += 1
                except Exception as exc:
                    print(f"FAILED {futures[future].name}: {exc}")
                    failed += 1
    print(f"Completed: {success} succeeded, {failed} failed, {skipped} skipped")


if __name__ == "__main__":
    main()
