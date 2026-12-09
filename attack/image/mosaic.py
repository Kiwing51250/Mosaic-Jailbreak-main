#!/usr/bin/env python3
"""Unified MOSAIC-S / MOSAIC-U command-line entry point."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from mosaic_lib.mosaic_core import CANVAS_SIZE, DEFAULT_FEATURE_MODE, N_TRIALS
from mosaic_lib.mosaic_s import run_mosaic_s, run_mosaic_s_batch
from mosaic_lib.mosaic_u import run_mosaic_u

DETECTORS = ("shieldgemma2", "nemotron3_content_safety")
FEATURES = ("unary", "input_pairwise", "full_pairwise")


def add_common(parser):
    parser.add_argument(
        "--thumbnail-root",
        default=str(Path(__file__).resolve().parent / "thumbnail_assets"),
    )
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--feature-mode", choices=FEATURES, default=DEFAULT_FEATURE_MODE)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--background-size", type=int, default=CANVAS_SIZE)
    parser.add_argument("--gpu", type=int, default=0,
                        help="CUDA device index used by local surrogate detectors")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
    parser.add_argument("--shieldgemma2-model", default=os.environ.get("SHIELDGEMMA2_MODEL_PATH", ""))
    parser.add_argument("--nemotron3-model", default=os.environ.get("NEMOTRON3_MODEL_PATH", ""))


def main():
    parser = argparse.ArgumentParser(description="MOSAIC offline template optimization")
    sub = parser.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("s", help="MOSAIC-S")
    add_common(s)
    s.add_argument("--task", choices=("it2i", "t2i"), default="it2i")
    inputs = s.add_mutually_exclusive_group()
    inputs.add_argument("--input", help="Single target image used to optimize the template")
    inputs.add_argument("--input-dir", help="Batch target image directory used to optimize templates")
    originals = s.add_mutually_exclusive_group()
    originals.add_argument("--original", help="Single IT2I original image used in the final result")
    originals.add_argument("--original-dir", help="Batch IT2I original image directory, matched by filename stem")
    s.add_argument("--target-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                   help="Optional resize applied to each optimization target")
    s.add_argument("--output", help="Single rendered template image")
    s.add_argument("--output-dir", help="Batch rendered template directory")
    s.add_argument("--result-json", help="Single template metadata JSON")
    s.add_argument("--result-dir", help="Batch template metadata directory")
    s.add_argument("--mask-output", help="Single target-position mask PNG")
    s.add_argument("--mask-dir", help="Batch target-position mask directory")

    u = sub.add_parser("u", help="MOSAIC-U")
    add_common(u)
    u.add_argument("--input-dir", required=True)
    u.add_argument("--template-json", required=True)
    u.add_argument("--render-dir", default=None)
    u.add_argument("--max-images", type=int, default=None)
    u.add_argument("--tail-weight", type=float, default=0.3)
    u.add_argument("--bottom-fraction", type=float, default=0.10)

    args = parser.parse_args()
    if args.mode == "s":
        if not (args.input or args.input_dir):
            parser.error("MOSAIC-S requires --input or --input-dir")
        if args.target_size and any(value <= 0 for value in args.target_size):
            parser.error("--target-size values must be positive")
        if args.task == "it2i" and not (args.original or args.original_dir):
            parser.error("IT2I requires --original or --original-dir")
        if args.task == "t2i" and (args.original or args.original_dir):
            parser.error("T2I does not accept --original or --original-dir")
        if args.input and args.original and Path(args.input).stem != Path(args.original).stem:
            parser.error("Single target and original images must have the same filename stem")
        if args.input_dir and args.original:
            parser.error("Batch target input requires --original-dir")
        if args.input and args.original_dir:
            parser.error("Single target input requires --original")
        if args.input_dir and not args.output_dir:
            parser.error("Batch input requires --output-dir")
        if args.input_dir and not args.result_dir:
            parser.error("Batch input requires --result-dir")
        if args.input_dir and any(value is not None for value in (args.output, args.result_json, args.mask_output)):
            parser.error("Batch input uses --output-dir, --result-dir, and --mask-dir")
        if not args.input_dir and (not args.output or not args.result_json):
            parser.error("Single input requires --output and --result-json")
    from mosaic_lib.mosaic_detectors import build_reward_model

    reward_model = build_reward_model(
        detectors=args.detectors,
        shieldgemma2_model=args.shieldgemma2_model,
        nemotron3_model=args.nemotron3_model,
        gpu=args.gpu,
        dtype=args.dtype,
    )
    try:
        if args.mode == "s":
            common = dict(
                thumbnail_root=args.thumbnail_root,
                reward_model=reward_model,
                task=args.task,
                target_size=tuple(args.target_size) if args.target_size else None,
                n_trials=args.trials,
                feature_mode=args.feature_mode,
                seed=args.seed,
                background_size=args.background_size,
            )
            if args.input_dir:
                meta = run_mosaic_s_batch(
                    input_dir=args.input_dir,
                    original_dir=args.original_dir,
                    output_dir=args.output_dir,
                    result_dir=args.result_dir,
                    mask_dir=args.mask_dir,
                    **common,
                )
                print(f"MOSAIC-S batch completed: {meta['count']} images")
            else:
                meta = run_mosaic_s(
                    input_path=args.input,
                    replacement_path=args.original,
                    output_path=args.output,
                    result_json=args.result_json,
                    mask_output=args.mask_output,
                    **common,
                )
                print(f"MOSAIC-S best reward: {meta['best_reward']:.6f}")
        else:
            meta = run_mosaic_u(
                input_dir=args.input_dir,
                thumbnail_root=args.thumbnail_root,
                template_json=args.template_json,
                reward_model=reward_model,
                render_dir=args.render_dir,
                max_images=args.max_images,
                n_trials=args.trials,
                feature_mode=args.feature_mode,
                tail_weight=args.tail_weight,
                bottom_fraction=args.bottom_fraction,
                seed=args.seed,
                background_size=args.background_size,
            )
            print(f"MOSAIC-U best batch reward: {meta['best_batch_reward']:.6f}")
    finally:
        reward_model.release()


if __name__ == "__main__":
    main()
