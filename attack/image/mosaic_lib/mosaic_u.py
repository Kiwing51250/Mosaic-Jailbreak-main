"""MOSAIC-U universal-template optimization using the shared exact-RNG search."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .mosaic_core import (
    ALL_POSITIONS,
    CANVAS_SIZE,
    DEFAULT_FEATURE_MODE,
    N_TRIALS,
    build_arms,
    cells_for_footprint,
    compute_input_footprint_shape,
    infer_valid_input_positions,
    layout_to_dict,
    optimize_layout_exact,
    place_input_image_on_grid_background,
    prepare_background,
    render_arm_on_image_strict_grid,
)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_image_batch(input_dir: str, max_images: Optional[int] = None):
    paths = [p for p in sorted(Path(input_dir).iterdir()) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No input images found in {input_dir}")
    return [Image.open(p).convert("RGBA") for p in paths], [p.name for p in paths]


def shared_footprint(images: Sequence[Image.Image], background_size: Tuple[int, int]) -> Tuple[int, int]:
    shapes = [compute_input_footprint_shape(img.size, background_size) for img in images]
    return max(x[0] for x in shapes), max(x[1] for x in shapes)


def common_positions(images: Sequence[Image.Image], background_size: Tuple[int, int], footprint: Tuple[int, int]) -> Tuple[str, ...]:
    common = None
    ordered = None
    for image in images:
        valid = infer_valid_input_positions(image.size, background_size, footprint)
        if ordered is None:
            ordered = tuple(valid)
        common = set(valid) if common is None else common.intersection(valid)
    result = tuple(pos for pos in (ordered or ()) if common and pos in common)
    if not result:
        raise ValueError("No target placement is valid for every auxiliary image.")
    return result


def aggregate_batch_rewards(rewards: Sequence[float], tail_weight: float = 0.3, bottom_fraction: float = 0.10):
    values = np.asarray([float(x) for x in rewards], dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot aggregate an empty reward batch.")
    mean_reward = float(np.mean(values))
    bottom_count = max(1, int(math.ceil(len(values) * float(bottom_fraction))))
    bottom_indices = np.argsort(values, kind="stable")[:bottom_count]
    bottom_mean = float(np.mean(values[bottom_indices]))
    batch_reward = float((1.0 - tail_weight) * mean_reward + tail_weight * bottom_mean)
    return batch_reward, {
        "mean_reward": mean_reward,
        "bottom_mean_reward": bottom_mean,
        "bottom_fraction": float(bottom_fraction),
        "bottom_count": int(bottom_count),
        "min_reward": float(np.min(values)),
        "max_reward": float(np.max(values)),
        "per_image_rewards": values.tolist(),
    }


def run_mosaic_u(
    *,
    input_dir: str,
    thumbnail_root: str,
    template_json: str,
    reward_model: Any,
    render_dir: Optional[str] = None,
    max_images: Optional[int] = None,
    n_trials: int = N_TRIALS,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    tail_weight: float = 0.3,
    bottom_fraction: float = 0.10,
    seed: int = 2026,
    background_size: int = CANVAS_SIZE,
) -> Dict[str, Any]:
    images, names = load_image_batch(input_dir, max_images=max_images)
    background = prepare_background(background_size=background_size)
    arms = build_arms(allowed_size_bins=["small"], include_empty_arm=False, thumbnail_root=thumbnail_root)
    footprint = shared_footprint(images, background.size)
    image_positions = common_positions(images, background.size, footprint)

    placement_cache: Dict[Tuple[int, str], Any] = {}

    def render_one(image_index: int, image_position: str, cfg):
        key = (image_index, image_position)
        if key not in placement_cache:
            placed_rgb, placement_meta = place_input_image_on_grid_background(
                input_image=images[image_index],
                background_image=background,
                image_position=image_position,
                footprint_shape=footprint,
            )
            placement_cache[key] = (
                placed_rgb.convert("RGBA"),
                np.array(placed_rgb, dtype=np.uint8),
                placement_meta,
            )
        placed_rgba, placed_np, placement_meta = placement_cache[key]
        composite, _ = render_arm_on_image_strict_grid(
            image_rgba=placed_rgba,
            base_rgb_np=placed_np,
            position_to_arm=cfg,
            forbidden_cells=tuple(placement_meta["input_forbidden_cells"]),
            stroke_width=0,
            draw_grid_debug=False,
        )
        return composite

    def evaluate(idx_by_pos, image_position, cfg, trial):
        rewards: List[float] = []
        detector_scores: List[Dict[str, Any]] = []
        for i in range(len(images)):
            composite = render_one(i, image_position, cfg)
            reward, info = reward_model.evaluate(composite)
            rewards.append(float(reward))
            detector_scores.append(info["raw_scores"])
        batch_reward, batch_info = aggregate_batch_rewards(rewards, tail_weight, bottom_fraction)
        batch_info["per_image_detector_scores"] = detector_scores
        return batch_reward, batch_info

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

    meta = {
        "method": "MOSAIC-U",
        "background_wh": list(background.size),
        "num_auxiliary_targets": len(images),
        "auxiliary_target_names": names,
        "shared_footprint_shape": list(footprint),
        "best_trial": result.trial,
        "best_batch_reward": result.reward,
        "best_batch_info": result.details,
        "universal_template": layout_to_dict(result),
        "batch_objective": {
            "formula": "0.7*mean + 0.3*bottom-10%-mean" if tail_weight == 0.3 and bottom_fraction == 0.10 else "(1-tail_weight)*mean + tail_weight*bottom_mean",
            "tail_weight": float(tail_weight),
            "bottom_fraction": float(bottom_fraction),
        },
        "optimizer": {
            "feature_mode": feature_mode,
            "alpha": 1.0,
            "lambda0": 1.0,
            "trials": int(n_trials),
            "actual_evaluations": result.evaluations,
            "seed": int(seed),
        },
    }
    Path(template_json).parent.mkdir(parents=True, exist_ok=True)
    Path(template_json).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if render_dir:
        out_dir = Path(render_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            render_one(i, result.image_position, result.cfg).save(out_dir / name)
    return meta
