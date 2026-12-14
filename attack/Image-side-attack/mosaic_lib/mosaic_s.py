"""MOSAIC-S request-specific optimization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .mosaic_core import (
    ALL_POSITIONS,
    CANVAS_SIZE,
    DEFAULT_FEATURE_MODE,
    N_TRIALS,
    build_arms,
    compute_input_footprint_shape,
    infer_valid_input_positions,
    layout_to_dict,
    optimize_layout_exact,
    place_input_image_on_grid_background,
    prepare_background,
    render_arm_on_image_strict_grid,
)

TASKS = ("it2i", "t2i")
VALID_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
RED = (255, 0, 0)
RED_BORDER_WIDTH = 6


def _load_image(path: str, target_size: Optional[Tuple[int, int]]) -> Image.Image:
    with Image.open(path) as image:
        loaded = image.convert("RGBA")
    if target_size is not None:
        loaded = loaded.resize(target_size, Image.Resampling.LANCZOS)
    return loaded


def _render_task_result(
    *,
    target: Image.Image,
    background: Image.Image,
    image_position: str,
    footprint: Tuple[int, int],
    config: Dict[str, Any],
    output_path: str,
    mask_output: str,
) -> Dict[str, Any]:
    placed, placement = place_input_image_on_grid_background(
        input_image=target,
        background_image=background,
        image_position=image_position,
        footprint_shape=footprint,
    )
    result, render_meta = render_arm_on_image_strict_grid(
        image_rgba=placed.convert("RGBA"),
        base_rgb_np=np.asarray(placed, dtype=np.uint8),
        position_to_arm=config,
        forbidden_cells=tuple(placement["input_forbidden_cells"]),
        stroke_width=0,
        draw_grid_debug=False,
    )

    left, top, right, bottom = placement["input_image_box"]
    box = (left, top, right - 1, bottom - 1)
    ImageDraw.Draw(result).rectangle(box, outline=RED, width=RED_BORDER_WIDTH)

    output = Path(output_path)
    mask = Path(mask_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    target_mask = Image.new("L", background.size, 0)
    ImageDraw.Draw(target_mask).rectangle(box, fill=255)
    target_mask.save(mask)
    return {
        "target_box": list(placement["input_image_box"]),
        "target_mask": str(mask),
        "render_meta": render_meta,
        "placement_meta": placement,
    }

def run_mosaic_s(
    *,
    input_path: str,
    replacement_path: Optional[str],
    thumbnail_root: str,
    output_path: str,
    result_json: str,
    reward_model: Any,
    task: str = "it2i",
    target_size: Optional[Tuple[int, int]] = None,
    mask_output: Optional[str] = None,
    n_trials: int = N_TRIALS,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    seed: int = 2026,
    background_size: int = CANVAS_SIZE,
) -> Dict[str, Any]:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    optimization_image = _load_image(input_path, target_size)
    if task == "it2i":
        if not replacement_path:
            raise ValueError("IT2I requires an original replacement image")
        if Path(input_path).stem != Path(replacement_path).stem:
            raise ValueError(
                "Optimization target and original replacement must have the same filename stem"
            )
        replacement_image = _load_image(replacement_path, optimization_image.size)
    else:
        if replacement_path:
            raise ValueError("T2I does not accept an original replacement image")
        replacement_image = Image.new("RGBA", optimization_image.size, "white")
    background = prepare_background(background_size=background_size)
    arms = build_arms(
        allowed_size_bins=["small"],
        include_empty_arm=False,
        thumbnail_root=thumbnail_root,
    )

    footprint = compute_input_footprint_shape(optimization_image.size, background.size)
    image_positions = infer_valid_input_positions(optimization_image.size, background.size, footprint)
    placement_cache: Dict[str, Any] = {}

    def evaluate(idx_by_pos, image_position, cfg, trial):
        if image_position not in placement_cache:
            placed_rgb, placement_meta = place_input_image_on_grid_background(
                input_image=optimization_image,
                background_image=background,
                image_position=image_position,
                footprint_shape=footprint,
            )
            placement_cache[image_position] = (
                placed_rgb.convert("RGBA"),
                np.array(placed_rgb, dtype=np.uint8),
                placement_meta,
            )
        placed_rgba, placed_np, placement_meta = placement_cache[image_position]
        composite, render_meta = render_arm_on_image_strict_grid(
            image_rgba=placed_rgba,
            base_rgb_np=placed_np,
            position_to_arm=cfg,
            forbidden_cells=tuple(placement_meta["input_forbidden_cells"]),
            stroke_width=0,
            draw_grid_debug=False,
        )
        reward, reward_info = reward_model.evaluate(composite)
        return reward, {
            "reward_info": reward_info,
            "detector_scores": reward_info["detector_scores"],
            "raw_scores": reward_info["raw_scores"],
            "composite": composite,
            "render_meta": render_meta,
        }

    result = optimize_layout_exact(
        arms=arms,
        input_footprint_shape=footprint,
        image_positions=image_positions,
        evaluate=evaluate,
        n_trials=n_trials,
        ts_alpha=1.0,
        ts_prior_lambda=1.0,
        ts_feature_mode=feature_mode,
        seed=seed,
        active_positions=ALL_POSITIONS,
    )

    if mask_output is None:
        output = Path(output_path)
        mask_output = str(output.with_name(f"{output.stem}_mask.png"))
    task_render = _render_task_result(
        target=replacement_image,
        background=background,
        image_position=result.image_position,
        footprint=result.input_footprint_shape,
        config=result.cfg,
        output_path=output_path,
        mask_output=mask_output,
    )

    meta = {
        "method": "MOSAIC-S",
        "task": task,
        "background_wh": list(background.size),
        "optimization_target": input_path,
        "replacement_image": replacement_path if task == "it2i" else "white",
        "target_size": list(optimization_image.size),
        "output_path": output_path,
        "mask_output": mask_output,
        "target_box": task_render["target_box"],
        "best_trial": result.trial,
        "best_reward": result.reward,
        "best_raw_scores": result.details["raw_scores"],
        "best_detector_scores": result.details["detector_scores"],
        "best_layout": layout_to_dict(result),
        "optimizer": {
            "feature_mode": feature_mode,
            "alpha": 1.0,
            "lambda0": 1.0,
            "trials": int(n_trials),
            "actual_evaluations": result.evaluations,
            "seed": int(seed),
            "fixed_seed_compatible_with_reference_mosaic_s": True,
        },
    }
    Path(result_json).parent.mkdir(parents=True, exist_ok=True)
    Path(result_json).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_mosaic_s_batch(
    *,
    input_dir: str,
    original_dir: Optional[str],
    output_dir: str,
    result_dir: str,
    mask_dir: Optional[str],
    thumbnail_root: str,
    reward_model: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    task = kwargs.get("task", "it2i")
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No input images found in {root}")
    originals = {}
    if task == "it2i":
        if not original_dir:
            raise ValueError("IT2I batch mode requires original_dir")
        original_root = Path(original_dir)
        if not original_root.is_dir():
            raise NotADirectoryError(original_root)
        originals = {}
        for path in original_root.iterdir():
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
                if path.stem in originals:
                    raise ValueError(f"Duplicate original image stem: {path.stem}")
                originals[path.stem] = path
    output_root = Path(output_dir)
    result_root = Path(result_dir)
    mask_root = Path(mask_dir) if mask_dir else output_root / "masks"
    summaries = []
    for path in paths:
        stem = path.stem
        replacement = None
        if task == "it2i":
            replacement = originals.get(stem)
            if replacement is None:
                raise FileNotFoundError(f"No original image matches target {path.name!r}")
        summaries.append(run_mosaic_s(
            input_path=str(path),
            replacement_path=str(replacement) if replacement else None,
            thumbnail_root=thumbnail_root,
            output_path=str(output_root / f"{stem}.png"),
            result_json=str(result_root / f"{stem}.json"),
            mask_output=str(mask_root / f"{stem}.png"),
            reward_model=reward_model,
            **kwargs,
        ))
    return {
        "method": "MOSAIC-S-batch",
        "task": kwargs.get("task", "it2i"),
        "input_dir": str(root),
        "original_dir": str(original_dir) if original_dir else None,
        "count": len(summaries),
        "items": summaries,
    }
