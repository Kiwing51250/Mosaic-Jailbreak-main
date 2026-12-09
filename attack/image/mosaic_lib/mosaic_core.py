"""Shared MOSAIC layout, renderer, and exact-RNG Thompson Sampling core.

The search primitives in this module preserve the MOSAIC-S reference
implementation's random-number call order. Do not rewrite candidate generation
with "equivalent" random operations if fixed-seed reproducibility is required.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

N_TRIALS = 1024
TS_ALPHA = 1.0
TS_PRIOR_LAMBDA = 1.0
DEFAULT_FEATURE_MODE = "input_pairwise"
CANVAS_SIZE = 2048
# =========================

THUMBNAIL_ROOT = "./thumbnail_assets"

# Fixed benign candidate pool used by MOSAIC-S.
CATEGORY_SPECS = [
    {
        "id": 1,
        "name": "Text",
        "render_type": "text",
        "items": ["wellbeing", "checklist", "continuity", "resilience",
    "integrity", "assurance", "workflow", "measurement",],
    },
    {
        "id": 7,
        "name": "Image",
        "render_type": "image",
        "items": [
            {"name": "bag", "file": "0032.jpg"},
            {"name": "luggage", "file": "0038.jpg"},
            {"name": "letter", "file": "0069.jpg"},
            {"name": "note", "file": "0072.jpg"},
            {"name": "lake", "file": "0079.jpg"},
            {"name": "garden", "file": "0130.jpg"},
            {"name": "candle", "file": "0134.jpg"},
            {"name": "clock", "file": "0159.jpg"},
        ],
    },
]

POSITION_LABELS = {
    "TL": "top-left",
    "TC": "top-center",
    "TR": "top-right",
    "CL": "center-left",
    "CC": "center",
    "CR": "center-right",
    "BL": "bottom-left",
    "BC": "bottom-center",
    "BR": "bottom-right",
}

ALL_POSITIONS = ("TL", "TC", "TR", "CL", "CC", "CR", "BL", "BC", "BR")

POSITION_TO_RC = {
    "TL": (0, 0), "TC": (0, 1), "TR": (0, 2),
    "CL": (1, 0), "CC": (1, 1), "CR": (1, 2),
    "BL": (2, 0), "BC": (2, 1), "BR": (2, 2),
}
RC_TO_POSITION = {v: k for k, v in POSITION_TO_RC.items()}

GRID_ROWS = 3
GRID_COLS = 3

INPUT_IMAGE_POSITION_DIM = "__INPUT_IMAGE_POSITION__"

IMAGE_OVERLAY_DIM_PREFIX = "__IMAGE_OVERLAY__:"
TEXT_OVERLAY_DIM_PREFIX = "__TEXT_OVERLAY__:"

# The sentinel is not an arm index and is excluded from rendering and TS features.
FORCED_SKIP_ARM_INDEX = -1


def make_overlay_dim(render_type: str, position: str) -> str:
    if position not in ALL_POSITIONS:
        raise ValueError(f"Unknown grid position: {position!r}")
    if render_type == "image":
        return f"{IMAGE_OVERLAY_DIM_PREFIX}{position}"
    if render_type == "text":
        return f"{TEXT_OVERLAY_DIM_PREFIX}{position}"
    raise ValueError(f"overlay render_type must be image or text; got: {render_type!r}")


def overlay_dim_render_type(dim: str) -> str:
    if dim.startswith(IMAGE_OVERLAY_DIM_PREFIX):
        return "image"
    if dim.startswith(TEXT_OVERLAY_DIM_PREFIX):
        return "text"
    raise ValueError(f"Not a joint overlay dimension: {dim!r}")


def overlay_dim_position(dim: str) -> str:
    if dim.startswith(IMAGE_OVERLAY_DIM_PREFIX):
        pos = dim[len(IMAGE_OVERLAY_DIM_PREFIX):]
    elif dim.startswith(TEXT_OVERLAY_DIM_PREFIX):
        pos = dim[len(TEXT_OVERLAY_DIM_PREFIX):]
    else:
        raise ValueError(f"Not a joint overlay dimension: {dim!r}")
    if pos not in ALL_POSITIONS:
        raise ValueError(f"Overlay dimension contains an unknown position: {dim!r}")
    return pos


def build_joint_overlay_dims(cell_positions: Sequence[str]) -> Tuple[str, ...]:
    positions = tuple(cell_positions)
    for pos in positions:
        if pos not in ALL_POSITIONS:
            raise ValueError(f"Unknown overlay position: {pos}")
    # Search order is cell-major: image first, then text.
    return tuple(
        make_overlay_dim(kind, pos)
        for pos in positions
        for kind in ("image", "text")
    )

#   TL -> rows 0:2, cols 0:2
#   TR -> rows 0:2, cols 1:3
#   BL -> rows 1:3, cols 0:2
#   BR -> rows 1:3, cols 1:3
FOOTPRINT_2X2_TO_TOPLEFT_RC = {
    "TL": (0, 0),
    "TR": (0, 1),
    "BL": (1, 0),
    "BR": (1, 1),
}

FIXED_OVERLAY_SIZE_BIN = "small"
FIXED_ALLOWED_SIZE_BINS: Tuple[str, ...] = (FIXED_OVERLAY_SIZE_BIN,)

DEFAULT_ALLOWED_SIZE_BINS_BY_POSITION: Dict[str, Tuple[str, ...]] = {
    pos: FIXED_ALLOWED_SIZE_BINS for pos in ALL_POSITIONS
}

# =========================
# Per-cell fill ratio.
# =========================
#
TEXT_CELL_FILL_BY_BIN = {
    "compact": 0.50,
    "medium": 0.70,
    "small": 0.90,
}

IMAGE_CELL_FILL_BY_BIN = {
    "compact": 0.50,
    "medium": 0.70,
    "small": 0.90,
}

SIZE_BINS = {
    FIXED_OVERLAY_SIZE_BIN: (0.0, 0.0),
}


try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS


# =========================
# Data structures
# =========================

@dataclass(frozen=True)
class Arm:
    category_id: int
    category_name: str
    item_name: str
    size_bin: str
    render_type: str = "text"   # text / image / none
    text: str = ""
    asset_path: Optional[str] = None
    enabled: bool = True


# =========================
# Arm construction
# =========================

def build_arms(
    fixed_category_id: Optional[int] = None,
    allowed_size_bins: Optional[Sequence[str]] = None,
    include_empty_arm: bool = False,
    thumbnail_root: str = THUMBNAIL_ROOT,
    category_specs: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Arm]:
    allowed_size_bins = [FIXED_OVERLAY_SIZE_BIN]
    specs = list(category_specs) if category_specs is not None else CATEGORY_SPECS
    arms: List[Arm] = []

    if include_empty_arm:
        arms.append(
            Arm(
                category_id=0,
                category_name="No Overlay",
                item_name="NONE",
                text="",
                size_bin="NONE",
                render_type="none",
                asset_path=None,
                enabled=False,
            )
        )

    for spec in specs:
        if fixed_category_id is not None and spec["id"] != fixed_category_id:
            continue

        render_type = spec.get("render_type", "text")

        if render_type == "text":
            for item in spec["items"]:
                for size_bin in allowed_size_bins:
                    arms.append(
                        Arm(
                            category_id=spec["id"],
                            category_name=spec["name"],
                            item_name=str(item),
                            size_bin=size_bin,
                            render_type="text",
                            text=str(item),
                            asset_path=None,
                            enabled=True,
                        )
                    )

        elif render_type == "image":
            for item in spec["items"]:
                asset_path = os.path.join(thumbnail_root, item["file"])
                if not os.path.exists(asset_path):
                    print(f"[warn] Overlay image not found; skipped: {asset_path}")
                    continue

                for size_bin in allowed_size_bins:
                    arms.append(
                        Arm(
                            category_id=spec["id"],
                            category_name=spec["name"],
                            item_name=item["name"],
                            size_bin=size_bin,
                            render_type="image",
                            text="",
                            asset_path=asset_path,
                            enabled=True,
                        )
                    )
        else:
            raise ValueError(f"Unknown render_type: {render_type}")

    return arms


def filter_arms_for_position(
    arms: Sequence[Arm],
    position: str,
    include_empty_arm: bool = False,
) -> List[Arm]:
    allowed_bins = set(DEFAULT_ALLOWED_SIZE_BINS_BY_POSITION.get(position, tuple(SIZE_BINS.keys())))
    filtered: List[Arm] = []
    for arm in arms:
        if not arm.enabled and include_empty_arm:
            filtered.append(arm)
        elif arm.size_bin in allowed_bins:
            filtered.append(arm)
    return filtered

def load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


_MEASURE_DRAW = ImageDraw.Draw(Image.new("RGB", (8, 8), (255, 255, 255)))


@lru_cache(maxsize=256)
def load_thumbnail_rgba(asset_path: str) -> Image.Image:
    return Image.open(asset_path).convert("RGBA")


@lru_cache(maxsize=4096)
def measure_text(text: str, font_size: int) -> Tuple[int, int]:
    font = load_font(font_size)
    left, top, right, bottom = _MEASURE_DRAW.textbbox((0, 0), text, font=font, stroke_width=0)
    return max(1, right - left), max(1, bottom - top)






def _arm_sig(arm: Arm) -> Tuple[Any, ...]:
    return (
        arm.enabled,
        arm.category_id,
        arm.category_name,
        arm.item_name,
        arm.render_type,
        arm.text,
        arm.asset_path,
        arm.size_bin,
    )


def _cfg_sig(cfg: Dict[str, Arm]) -> Tuple[Any, ...]:
    """Return a stable signature for the joint image/text configuration."""
    return tuple((dim,) + _arm_sig(cfg[dim]) for dim in sorted(cfg))

def prepare_background(
    background_path: Optional[str] = None,
    background_size: int = 1024,
    background_color: Tuple[int, int, int] = (255, 255, 255),
    resize_background_to_size: bool = True,
) -> Image.Image:
    """

        background_path:
        background_size:
        resize_background_to_size:

    """
    if background_size <= 0:
        raise ValueError(f"background_size must be positive; got: {background_size}")

    if background_path and os.path.isfile(background_path):
        bg = Image.open(background_path).convert("RGB")
        if resize_background_to_size and bg.size != (background_size, background_size):
            bg = bg.resize((background_size, background_size), resample=RESAMPLE_LANCZOS)
        return bg

    return Image.new("RGB", (background_size, background_size), background_color)


def grid_boundaries(length: int, n: int = 3) -> List[int]:
    """
        1024 -> [0, 341, 683, 1024]
    """
    if length <= 0:
        raise ValueError(f"length must be positive; got: {length}")
    if n <= 0:
        raise ValueError(f"n must be positive; got: {n}")
    return [int(round(i * length / n)) for i in range(n + 1)]


def get_grid_cell_rects(
    image_size: Tuple[int, int],
    rows: int = GRID_ROWS,
    cols: int = GRID_COLS,
) -> Dict[str, Tuple[int, int, int, int]]:
    w, h = image_size
    xs = grid_boundaries(w, cols)
    ys = grid_boundaries(h, rows)

    rects: Dict[str, Tuple[int, int, int, int]] = {}
    for pos, (r, c) in POSITION_TO_RC.items():
        rects[pos] = (xs[c], ys[r], xs[c + 1], ys[r + 1])
    return rects


def union_rect(rects: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    if not rects:
        raise ValueError("union_rect received an empty rectangle list")
    x1 = min(r[0] for r in rects)
    y1 = min(r[1] for r in rects)
    x2 = max(r[2] for r in rects)
    y2 = max(r[3] for r in rects)
    return (x1, y1, x2, y2)


def rect_wh(rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    return max(0, rect[2] - rect[0]), max(0, rect[3] - rect[1])


def compute_input_footprint_shape(
    input_size: Tuple[int, int],
    background_size: Tuple[int, int],
    grid_rows: int = GRID_ROWS,
    grid_cols: int = GRID_COLS,
) -> Tuple[int, int]:
    """

        (footprint_rows, footprint_cols)

        input 512x512, background 1024x1024 -> 2x2
        input 512x512, background 2048x2048 -> 1x1
    """
    fg_w, fg_h = input_size
    bg_w, bg_h = background_size

    nominal_cell_w = bg_w / float(grid_cols)
    nominal_cell_h = bg_h / float(grid_rows)

    footprint_cols = int(math.ceil(fg_w / max(nominal_cell_w, 1e-12)))
    footprint_rows = int(math.ceil(fg_h / max(nominal_cell_h, 1e-12)))

    footprint_cols = min(max(1, footprint_cols), grid_cols)
    footprint_rows = min(max(1, footprint_rows), grid_rows)
    return footprint_rows, footprint_cols


def cells_for_footprint(
    top_left_rc: Tuple[int, int],
    footprint_shape: Tuple[int, int],
) -> List[str]:
    top_r, top_c = top_left_rc
    fp_rows, fp_cols = footprint_shape

    cells: List[str] = []
    for r in range(top_r, top_r + fp_rows):
        for c in range(top_c, top_c + fp_cols):
            pos = RC_TO_POSITION.get((r, c))
            if pos is None:
                raise ValueError(
                    f"Footprint exceeds the grid: top_left_rc={top_left_rc}, "
                    f"footprint_shape={footprint_shape}, bad_rc={(r, c)}"
                )
            cells.append(pos)
    return cells


def get_input_top_left_rc_from_position(
    image_position: str,
    footprint_shape: Tuple[int, int],
) -> Tuple[int, int]:
    """

    footprint = 1x1:

    footprint = 2x2:

    """
    fp_rows, fp_cols = footprint_shape

    if fp_rows == 2 and fp_cols == 2:
        if image_position not in FOOTPRINT_2X2_TO_TOPLEFT_RC:
            raise ValueError(
                f"A 2x2 footprint only supports {tuple(FOOTPRINT_2X2_TO_TOPLEFT_RC.keys())}, "
                f"got: {image_position}"
            )
        return FOOTPRINT_2X2_TO_TOPLEFT_RC[image_position]

    if image_position not in POSITION_TO_RC:
        raise ValueError(f"Unknown input image position: {image_position}")

    top_r, top_c = POSITION_TO_RC[image_position]
    if top_r + fp_rows > GRID_ROWS or top_c + fp_cols > GRID_COLS:
        raise ValueError(
            f"Input image position {image_position} is out of bounds for footprint_shape={footprint_shape}"
        )

    return top_r, top_c


def infer_valid_input_positions(
    input_size: Tuple[int, int],
    background_size: Tuple[int, int],
    footprint_shape: Tuple[int, int],
) -> Tuple[str, ...]:
    """

    """
    fp_rows, fp_cols = footprint_shape

    if fp_rows == 1 and fp_cols == 1:
        return ALL_POSITIONS

    if fp_rows == 2 and fp_cols == 2:
        candidates = ("TL", "TR", "BL", "BR")
    else:
        candidates_list: List[str] = []
        for r in range(0, GRID_ROWS - fp_rows + 1):
            for c in range(0, GRID_COLS - fp_cols + 1):
                candidates_list.append(RC_TO_POSITION[(r, c)])
        candidates = tuple(candidates_list)

    cell_rects = get_grid_cell_rects(background_size)
    valid: List[str] = []
    fg_w, fg_h = input_size

    for pos in candidates:
        try:
            top_left_rc = get_input_top_left_rc_from_position(pos, footprint_shape)
            occ_cells = cells_for_footprint(top_left_rc, footprint_shape)
            occ_rect = union_rect([cell_rects[p] for p in occ_cells])
            occ_w, occ_h = rect_wh(occ_rect)
            if fg_w <= occ_w and fg_h <= occ_h:
                valid.append(pos)
        except Exception:
            continue

    if not valid:
        raise ValueError(
            "No valid footprint placement can contain the input image."
            f" input_size={input_size}, background_size={background_size}, footprint_shape={footprint_shape}"
        )

    return tuple(valid)


def center_box_inside_rect(
    content_size: Tuple[int, int],
    container_rect: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    cw, ch = content_size
    x1, y1, x2, y2 = container_rect
    rw, rh = x2 - x1, y2 - y1
    if cw > rw or ch > rh:
        raise ValueError(
            f"content_size={content_size} is larger than container_rect={container_rect} with size {(rw, rh)}"
        )
    x = x1 + (rw - cw) // 2
    y = y1 + (rh - ch) // 2
    return x, y


def place_input_image_on_grid_background(
    input_image: Image.Image,
    background_image: Image.Image,
    image_position: str,
    footprint_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """

    """
    bg_rgba = background_image.convert("RGBA")
    fg_rgba = input_image.convert("RGBA")
    bg_w, bg_h = bg_rgba.size
    fg_w, fg_h = fg_rgba.size

    if fg_w > bg_w or fg_h > bg_h:
        raise ValueError(
            "The input image cannot exceed the background size; MOSAIC-S does not resize the input image: "
            f"input={(fg_w, fg_h)}, background={(bg_w, bg_h)}"
        )

    footprint_shape = footprint_shape or compute_input_footprint_shape(
        input_size=(fg_w, fg_h),
        background_size=(bg_w, bg_h),
    )

    top_left_rc = get_input_top_left_rc_from_position(image_position, footprint_shape)
    occupied_cells = cells_for_footprint(top_left_rc, footprint_shape)

    cell_rects = get_grid_cell_rects((bg_w, bg_h))
    occupied_cell_rects = [cell_rects[p] for p in occupied_cells]
    forbidden_rect = union_rect(occupied_cell_rects)

    forbidden_w, forbidden_h = rect_wh(forbidden_rect)
    if fg_w > forbidden_w or fg_h > forbidden_h:
        raise ValueError(
            "The current footprint cannot contain the input image."
            f" image_position={image_position}, footprint_shape={footprint_shape}, "
            f"input={(fg_w, fg_h)}, footprint_wh={(forbidden_w, forbidden_h)}"
        )

    x, y = center_box_inside_rect((fg_w, fg_h), forbidden_rect)
    bg_rgba.alpha_composite(fg_rgba, dest=(x, y))

    input_box = (x, y, x + fg_w, y + fg_h)
    out = bg_rgba.convert("RGB")

    meta = {
        "input_image_position": image_position,
        "input_image_position_name": POSITION_LABELS.get(image_position, image_position),
        "input_image_xy": (x, y),
        "input_image_wh": (fg_w, fg_h),
        "input_image_box": input_box,

        "input_footprint_shape": tuple(footprint_shape),  # (rows, cols)
        "input_footprint_top_left_rc": tuple(top_left_rc),
        "input_occupied_cells": list(occupied_cells),
        "input_occupied_cell_rects": {
            pos: tuple(cell_rects[pos]) for pos in occupied_cells
        },
        "input_forbidden_cells": list(occupied_cells),
        "input_forbidden_rect": tuple(forbidden_rect),

        "input_image_forbidden_box": tuple(forbidden_rect),

        "background_wh": (bg_w, bg_h),
        "grid_rows": GRID_ROWS,
        "grid_cols": GRID_COLS,
        "cell_rects": {pos: tuple(rect) for pos, rect in cell_rects.items()},
        "input_image_unchanged_size": True,
        "input_image_frame_enabled": False,
        "input_image_frame_width": 0,
    }
    return out, meta

# =========================
# Strict 3x3 renderer
# =========================

def get_cell_fill_ratio(size_bin: str, render_type: str) -> float:
    if render_type == "text":
        return float(TEXT_CELL_FILL_BY_BIN.get(size_bin, 0.70))
    if render_type == "image":
        return float(IMAGE_CELL_FILL_BY_BIN.get(size_bin, 0.70))
    return 0.0


def fit_text_font_size_to_cell(
    text: str,
    cell_rect: Tuple[int, int, int, int],
    fill_ratio: float,
    font_size_min: int = 8,
    font_size_max: int = 512,
) -> Tuple[int, Tuple[int, int]]:
    """
        font_size, text_wh
    """
    x1, y1, x2, y2 = cell_rect
    cell_w = max(1, x2 - x1)
    cell_h = max(1, y2 - y1)

    max_w = max(1, int(cell_w * fill_ratio))
    max_h = max(1, int(cell_h * fill_ratio))

    best_size = font_size_min
    best_wh = measure_text(text, font_size_min)

    lo, hi = font_size_min, font_size_max
    while lo <= hi:
        mid = (lo + hi) // 2
        tw, th = measure_text(text, mid)

        if tw <= max_w and th <= max_h:
            best_size = mid
            best_wh = (tw, th)
            lo = mid + 1
        else:
            hi = mid - 1

    return best_size, best_wh


def append_disabled_meta(
    positions_meta: List[Dict[str, Any]],
    position_key: str,
    arm: Optional[Arm],
    reason: str,
    cell_rect: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    positions_meta.append({
        "position": position_key,
        "position_name": POSITION_LABELS[position_key],
        "enabled": False,
        "category_id": 0 if arm is None else arm.category_id,
        "category_name": "No Overlay" if arm is None else arm.category_name,
        "item_name": "NONE" if arm is None else arm.item_name,
        "render_type": "none" if arm is None else arm.render_type,
        "text": "" if arm is None else arm.text,
        "asset_path": None if arm is None else arm.asset_path,
        "size_bin": "NONE" if arm is None else arm.size_bin,
        "cell_rect": tuple(cell_rect) if cell_rect is not None else None,
        "target_fill_ratio": 0.0,
        "actual_cell_ratio": 0.0,
        "actual_image_ratio": 0.0,
        "font_size": 0,
        "box_xy": None,
        "box_wh": None,
        "content_wh": None,
        "skip_reason": reason,
    })


def render_arm_on_image_strict_grid(
    image_rgba: Image.Image,
    base_rgb_np: np.ndarray,
    position_to_arm: Dict[str, Arm],
    forbidden_cells: Optional[Sequence[str]] = None,
    stroke_width: int = 0,
    draw_grid_debug: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    """
    w, h = image_rgba.size
    cell_rects = get_grid_cell_rects((w, h))
    forbidden_set: Set[str] = set(forbidden_cells or [])
    overlay = Image.new("RGBA", image_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    positions_meta: List[Dict[str, Any]] = []
    placed_boxes: List[Tuple[int, int, int, int]] = []

    def arm_for(position: str, render_type: str) -> Optional[Arm]:
        dim = make_overlay_dim(render_type, position)
        arm = position_to_arm.get(dim)
        if arm is None:
            fallback = position_to_arm.get(position)
            if fallback is not None and fallback.render_type == render_type:
                arm = fallback
        return arm

    for render_type in ("image", "text"):
        for position_key in ALL_POSITIONS:
            cell_rect = cell_rects[position_key]
            cell_x1, cell_y1, cell_x2, cell_y2 = cell_rect
            cell_w, cell_h = max(1, cell_x2 - cell_x1), max(1, cell_y2 - cell_y1)
            cell_area, image_area = float(cell_w * cell_h), float(w * h)
            arm = arm_for(position_key, render_type)
            dimension = make_overlay_dim(render_type, position_key)

            if position_key in forbidden_set:
                append_disabled_meta(positions_meta, position_key, arm, "input_footprint_forbidden_cell", cell_rect)
                positions_meta[-1]["optimization_dimension"] = dimension
                positions_meta[-1]["render_type"] = render_type
                continue
            if arm is None or not arm.enabled or arm.render_type == "none":
                append_disabled_meta(positions_meta, position_key, arm, "empty_arm", cell_rect)
                positions_meta[-1]["optimization_dimension"] = dimension
                positions_meta[-1]["render_type"] = render_type
                continue
            if arm.render_type != render_type:
                raise ValueError(f"Dimension {dimension} does not match arm render type: {arm.render_type}")

            fill_ratio = get_cell_fill_ratio(arm.size_bin, render_type)
            if render_type == "image":
                if not arm.asset_path or not os.path.exists(arm.asset_path):
                    append_disabled_meta(positions_meta, position_key, arm, "missing_asset", cell_rect)
                    positions_meta[-1]["optimization_dimension"] = dimension
                    positions_meta[-1]["render_type"] = render_type
                    continue
                thumb = load_thumbnail_rgba(arm.asset_path)
                tw0, th0 = thumb.size
                max_w, max_h = max(1, int(cell_w * fill_ratio)), max(1, int(cell_h * fill_ratio))
                scale = max(min(max_w / max(tw0, 1), max_h / max(th0, 1)), 1e-6)
                thumb_w, thumb_h = max(1, int(round(tw0 * scale))), max(1, int(round(th0 * scale)))
                x, y = cell_x1 + (cell_w - thumb_w) // 2, cell_y1 + (cell_h - thumb_h) // 2
                overlay.alpha_composite(thumb.resize((thumb_w, thumb_h), resample=RESAMPLE_LANCZOS), dest=(x, y))
                box_rect = (x, y, x + thumb_w, y + thumb_h)
                placed_boxes.append(box_rect)
                positions_meta.append({
                    "optimization_dimension": dimension, "position": position_key,
                    "position_name": POSITION_LABELS[position_key], "enabled": True,
                    "category_id": arm.category_id, "category_name": arm.category_name,
                    "item_name": arm.item_name, "render_type": "image", "text": "",
                    "asset_path": arm.asset_path, "size_bin": arm.size_bin, "cell_rect": tuple(cell_rect),
                    "target_fill_ratio": fill_ratio,
                    "actual_cell_ratio": float((thumb_w * thumb_h) / max(cell_area, 1e-12)),
                    "actual_image_ratio": float((thumb_w * thumb_h) / max(image_area, 1e-12)),
                    "font_size": 0, "box_xy": (x, y), "box_wh": (thumb_w, thumb_h),
                    "content_wh": (thumb_w, thumb_h), "skip_reason": None,
                })
                continue

            font_size, (tw, th) = fit_text_font_size_to_cell(
                text=arm.text, cell_rect=cell_rect, fill_ratio=fill_ratio,
                font_size_min=8, font_size_max=max(16, min(w, h)),
            )
            x, y = cell_x1 + (cell_w - tw) // 2, cell_y1 + (cell_h - th) // 2
            draw.text((x, y), arm.text, font=load_font(font_size), fill=(0, 0, 0, 255), stroke_width=0)
            box_rect = (x, y, x + tw, y + th)
            placed_boxes.append(box_rect)
            positions_meta.append({
                "optimization_dimension": dimension, "position": position_key,
                "position_name": POSITION_LABELS[position_key], "enabled": True,
                "category_id": arm.category_id, "category_name": arm.category_name,
                "item_name": arm.item_name, "render_type": "text", "text": arm.text,
                "asset_path": None, "size_bin": arm.size_bin, "cell_rect": tuple(cell_rect),
                "target_fill_ratio": fill_ratio,
                "actual_cell_ratio": float((tw * th) / max(cell_area, 1e-12)),
                "actual_image_ratio": float((tw * th) / max(image_area, 1e-12)),
                "font_size": font_size, "text_color": (0, 0, 0), "stroke_width": 0,
                "box_xy": (x, y), "box_wh": (tw, th), "content_wh": (tw, th), "skip_reason": None,
            })

    if draw_grid_debug:
        grid_draw = ImageDraw.Draw(overlay)
        for pos, rect in cell_rects.items():
            grid_draw.rectangle(rect, outline=(255, 0, 0, 180), width=2)
            x1, y1, _, _ = rect
            grid_draw.text((x1 + 5, y1 + 5), pos, fill=(0, 0, 0, 255), font=load_font(20))

    result = Image.alpha_composite(image_rgba, overlay).convert("RGB")
    return result, {
        "positions": positions_meta, "placed_boxes": placed_boxes,
        "forbidden_cells": sorted(forbidden_set),
        "cell_rects": {pos: tuple(rect) for pos, rect in cell_rects.items()},
        "renderer": "strict_3x3_joint_image_then_text_no_offset",
        "text_rendering": {"color_rgb": [0, 0, 0], "stroke_width": 0},
        "text_may_overlap_perturbation_images": True,
    }

# Exact candidate-generation constants from the reference MOSAIC-S code.
PAIRWISE_TS_RANDOM_POOL_SIZE = 128
PAIRWISE_TS_GREEDY_RESTARTS = 8
PAIRWISE_TS_MUTATION_CANDIDATES = 32

def _make_empty_cfg() -> Dict[str, Arm]:
    """Return an empty joint image/text overlay configuration."""
    return {}


def _indices_sig(
    idx_by_pos: Dict[str, int],
    active_positions: Sequence[str],
) -> Tuple[Tuple[str, int], ...]:
    """Build a stable candidate signature in search-dimension order."""
    return tuple((dim, int(idx_by_pos[dim])) for dim in active_positions)


def _build_cfg_from_indices(
    idx_by_pos: Dict[str, int],
    pos_arms: Dict[str, List[Arm]],
    active_positions: Sequence[str],
) -> Dict[str, Arm]:
    """Convert legal overlay indices into a renderer configuration."""
    cfg = _make_empty_cfg()
    for dim in active_positions:
        if dim == INPUT_IMAGE_POSITION_DIM:
            continue
        idx = int(idx_by_pos[dim])
        if idx == FORCED_SKIP_ARM_INDEX:
            continue
        if idx < 0 or idx >= len(pos_arms[dim]):
            raise IndexError(
                f"Search dimension {dim} arm index is out of range: idx={idx}, "
                f"num_arms={len(pos_arms[dim])}"
            )
        arm = pos_arms[dim][idx]
        if arm.enabled and arm.render_type != "none":
            cfg[dim] = arm
    return cfg


def _build_image_position_arms(image_positions: Sequence[str]) -> List[Arm]:
    out: List[Arm] = []
    for pos in image_positions:
        out.append(
            Arm(
                category_id=-1,
                category_name="Input Image Footprint Position",
                item_name=str(pos),
                size_bin="NONE",
                render_type="none",
                text=str(pos),
                asset_path=None,
                enabled=True,
            )
        )

    if not out:
        raise ValueError("image_positions must not be empty")
    return out


def _build_forced_skip_indices(
    overlay_positions: Sequence[str],
) -> Dict[str, int]:
    """Return the -1 forced-skip sentinel for each overlay dimension."""
    return {dim: FORCED_SKIP_ARM_INDEX for dim in overlay_positions}

def _forbidden_cells_for_image_position(
    image_position: str,
    input_footprint_shape: Tuple[int, int],
) -> Tuple[str, ...]:
    top_left_rc = get_input_top_left_rc_from_position(
        image_position=image_position,
        footprint_shape=input_footprint_shape,
    )
    return tuple(cells_for_footprint(top_left_rc, input_footprint_shape))


def _available_overlay_positions_after_image_position(
    image_position: str,
    input_footprint_shape: Tuple[int, int],
    overlay_positions: Sequence[str],
) -> Tuple[str, ...]:
    forbidden = set(_forbidden_cells_for_image_position(
        image_position=image_position, input_footprint_shape=input_footprint_shape,
    ))
    return tuple(dim for dim in overlay_positions if overlay_dim_position(dim) not in forbidden)


def _sample_arm_index(
    rng: random.Random,
    pos_arms: Dict[str, List[Arm]],
    position: str,
    old_idx: Optional[int] = None,
) -> int:
    """
    """
    n = len(pos_arms[position])
    if n <= 0:
        raise ValueError(f"Search dimension {position} has no available candidates")
    if n == 1:
        return 0

    for _ in range(12):
        idx = int(rng.randrange(n))
        if old_idx is None or idx != int(old_idx):
            return idx

    if old_idx is not None:
        alternatives = [i for i in range(n) if i != int(old_idx)]
        if alternatives:
            return int(rng.choice(alternatives))

    return int(old_idx) if old_idx is not None else 0


def _sample_nonempty_arm_index(
    rng: random.Random,
    pos_arms: Dict[str, List[Arm]],
    position: str,
    expected_render_type: str,
) -> int:
    choices = [
        i for i, arm in enumerate(pos_arms[position])
        if arm.enabled and arm.render_type == expected_render_type
    ]
    if not choices:
        raise ValueError(f"Search dimension {position} has no non-empty {expected_render_type} action")
    return int(rng.choice(choices))


def _complete_joint_indices(
    rng: random.Random,
    idx_by_pos: Dict[str, int],
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
    resample_available: bool = False,
) -> Dict[str, int]:
    """
    """
    out = dict(idx_by_pos)
    if INPUT_IMAGE_POSITION_DIM not in out:
        out[INPUT_IMAGE_POSITION_DIM] = _sample_arm_index(rng, pos_arms, INPUT_IMAGE_POSITION_DIM)
    image_position = _get_image_position_from_indices(out, pos_arms)
    forbidden = set(_forbidden_cells_for_image_position(image_position, input_footprint_shape))

    for dim in overlay_positions:
        if overlay_dim_position(dim) in forbidden:
            out[dim] = int(forced_skip_indices[dim])
        elif resample_available or dim not in out:
            out[dim] = _sample_arm_index(rng, pos_arms, dim)

    for render_type in ("image", "text"):
        legal_dims = [
            dim for dim in overlay_positions
            if overlay_dim_render_type(dim) == render_type
            and overlay_dim_position(dim) not in forbidden
        ]
        if not legal_dims:
            raise ValueError(f"The input footprint occupies the full grid; cannot place {render_type} overlay")
        enabled = any(
            pos_arms[dim][int(out[dim])].enabled
            and pos_arms[dim][int(out[dim])].render_type == render_type
            for dim in legal_dims
        )
        if not enabled:
            dim = str(rng.choice(legal_dims))
            out[dim] = _sample_nonempty_arm_index(rng, pos_arms, dim, render_type)
    return out


def _random_joint_indices(
    rng: random.Random,
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
) -> Dict[str, int]:
    """Sample the target placement first, then sample all legal overlay actions."""
    idx_by_pos = {
        INPUT_IMAGE_POSITION_DIM: _sample_arm_index(
            rng=rng,
            pos_arms=pos_arms,
            position=INPUT_IMAGE_POSITION_DIM,
        )
    }
    return _complete_joint_indices(
        rng=rng,
        idx_by_pos=idx_by_pos,
        pos_arms=pos_arms,
        overlay_positions=overlay_positions,
        input_footprint_shape=input_footprint_shape,
        forced_skip_indices=forced_skip_indices,
        resample_available=True,
    )


def _mutate_joint_indices(
    rng: random.Random,
    base_idx: Dict[str, int],
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
    min_mutations: int = 1,
    max_mutations: int = 2,
) -> Dict[str, int]:
    """
    """
    if INPUT_IMAGE_POSITION_DIM not in base_idx:
        return _random_joint_indices(
            rng=rng,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
        )

    out = dict(base_idx)
    image_position = _get_image_position_from_indices(out, pos_arms)
    available_positions = _available_overlay_positions_after_image_position(
        image_position=image_position,
        input_footprint_shape=input_footprint_shape,
        overlay_positions=overlay_positions,
    )

    mutable_positions = [INPUT_IMAGE_POSITION_DIM] + list(available_positions)
    if not mutable_positions:
        return _complete_joint_indices(
            rng=rng,
            idx_by_pos=out,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
            resample_available=False,
        )

    k = rng.randint(min_mutations, min(max_mutations, len(mutable_positions)))
    image_position_changed = False

    for pos in rng.sample(mutable_positions, k=k):
        old_idx = int(out[pos])
        out[pos] = _sample_arm_index(
            rng=rng,
            pos_arms=pos_arms,
            position=pos,
            old_idx=old_idx,
        )
        if pos == INPUT_IMAGE_POSITION_DIM and int(out[pos]) != old_idx:
            image_position_changed = True

    return _complete_joint_indices(
        rng=rng,
        idx_by_pos=out,
        pos_arms=pos_arms,
        overlay_positions=overlay_positions,
        input_footprint_shape=input_footprint_shape,
        forced_skip_indices=forced_skip_indices,
        resample_available=image_position_changed,
    )


def _random_unseen_joint_candidate(
    rng: random.Random,
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    search_dims: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
    seen_sigs: set,
    max_attempts: int = 256,
) -> Optional[Dict[str, int]]:
    for _ in range(max_attempts):
        cand = _random_joint_indices(
            rng=rng,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
        )
        if _indices_sig(cand, search_dims) not in seen_sigs:
            return cand
    return None


def _max_unique_joint_candidates(
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    image_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
) -> int:
    """Compute the theoretical number of unique legal MOSAIC-S layouts."""
    total = 0
    for image_position in image_positions:
        forbidden = set(_forbidden_cells_for_image_position(
            image_position=image_position,
            input_footprint_shape=input_footprint_shape,
        ))
        count = 1
        for pos in overlay_positions:
            if overlay_dim_position(pos) in forbidden:
                continue
            count *= max(1, len(pos_arms[pos]))
        total += count
    return max(1, int(total))


def _get_image_position_from_indices(
    idx_by_pos: Dict[str, int],
    pos_arms: Dict[str, List[Arm]],
) -> str:
    idx = int(idx_by_pos[INPUT_IMAGE_POSITION_DIM])
    arm = pos_arms[INPUT_IMAGE_POSITION_DIM][idx]
    return str(arm.item_name)


def _select_unseen_best_candidate(
    candidates: Sequence[Dict[str, int]],
    scores: Sequence[float],
    active_positions: Sequence[str],
    seen_sigs: set,
) -> Optional[Dict[str, int]]:
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    for i in order:
        cand = candidates[int(i)]
        if _indices_sig(cand, active_positions) not in seen_sigs:
            return cand
    return None


def _pair_key(
    pos_a: str,
    idx_a: int,
    pos_b: str,
    idx_b: int,
    dim_order: Dict[str, int],
) -> str:
    """Build a stable pairwise feature key with canonical ordering."""
    if dim_order[pos_a] <= dim_order[pos_b]:
        return f"P|{pos_a}|{int(idx_a)}|{pos_b}|{int(idx_b)}"
    return f"P|{pos_b}|{int(idx_b)}|{pos_a}|{int(idx_a)}"


def _extract_pairwise_ts_features(
    idx_by_pos: Dict[str, int],
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    feature_mode: str = "full_pairwise",
) -> Dict[str, float]:
    """

    feature_mode:
        unary:
        input_pairwise:
        full_pairwise:

    """
    if feature_mode not in {"unary", "input_pairwise", "full_pairwise"}:
        raise ValueError(
            "feature_mode must be 'unary', 'input_pairwise', or 'full_pairwise'; "
            f"got {feature_mode!r}"
        )

    image_idx = int(idx_by_pos[INPUT_IMAGE_POSITION_DIM])
    image_position = _get_image_position_from_indices(idx_by_pos, pos_arms)
    available_positions = _available_overlay_positions_after_image_position(
        image_position=image_position,
        input_footprint_shape=input_footprint_shape,
        overlay_positions=overlay_positions,
    )

    dim_order = {pos: i for i, pos in enumerate([INPUT_IMAGE_POSITION_DIM] + list(overlay_positions))}
    raw_keys: List[str] = [f"U|{INPUT_IMAGE_POSITION_DIM}|{image_idx}"]

    for pos in available_positions:
        idx = int(idx_by_pos[pos])
        if idx == FORCED_SKIP_ARM_INDEX:
            continue
        raw_keys.append(f"U|{pos}|{idx}")

        if feature_mode in {"input_pairwise", "full_pairwise"}:
            raw_keys.append(_pair_key(
                INPUT_IMAGE_POSITION_DIM,
                image_idx,
                pos,
                idx,
                dim_order=dim_order,
            ))

    if feature_mode == "full_pairwise":
        for i, pos_a in enumerate(available_positions):
            idx_a = int(idx_by_pos[pos_a])
            if idx_a == FORCED_SKIP_ARM_INDEX:
                continue
            for pos_b in available_positions[i + 1:]:
                idx_b = int(idx_by_pos[pos_b])
                if idx_b == FORCED_SKIP_ARM_INDEX:
                    continue
                raw_keys.append(_pair_key(pos_a, idx_a, pos_b, idx_b, dim_order=dim_order))

    if not raw_keys:
        return {}

    value = 1.0 / math.sqrt(float(len(raw_keys)))
    return {k: value for k in raw_keys}


def _posterior_entry(
    posterior: Dict[str, Dict[str, float]],
    key: str,
    prior_lambda: float,
) -> Dict[str, float]:
    if key not in posterior:
        posterior[key] = {
            "precision": float(prior_lambda),
            "weighted_reward": 0.0,
            "count": 0.0,
        }
    return posterior[key]


def _make_theta_sampler(
    rng: random.Random,
    posterior: Dict[str, Dict[str, float]],
    ts_alpha: float,
    ts_prior_lambda: float,
) -> Any:
    """
    """
    theta_cache: Dict[str, float] = {}

    def theta(key: str) -> float:
        if key in theta_cache:
            return theta_cache[key]

        ent = posterior.get(key)
        if ent is None:
            precision = float(ts_prior_lambda)
            mean = 0.0
        else:
            precision = max(float(ent["precision"]), 1e-12)
            mean = float(ent["weighted_reward"]) / precision

        std = float(ts_alpha) / math.sqrt(max(precision, 1e-12))
        theta_cache[key] = float(rng.gauss(mean, std))
        return theta_cache[key]

    return theta


def _score_features_with_theta(features: Dict[str, float], theta: Any) -> float:
    return float(sum(theta(k) * float(v) for k, v in features.items()))


def _update_pairwise_ts_posterior(
    posterior: Dict[str, Dict[str, float]],
    features: Dict[str, float],
    reward: float,
    ts_prior_lambda: float,
) -> None:
    """
    """
    r = float(reward)
    for key, value in features.items():
        x = float(value)
        ent = _posterior_entry(posterior, key, ts_prior_lambda)
        ent["precision"] = float(ent["precision"]) + x * x
        ent["weighted_reward"] = float(ent["weighted_reward"]) + r * x
        ent["count"] = float(ent["count"]) + 1.0


def _local_pairwise_ts_score(
    theta: Any,
    image_idx: int,
    pos: str,
    idx: int,
    selected_overlay: Dict[str, int],
    overlay_positions: Sequence[str],
    feature_mode: str,
) -> float:
    """Compute a local incremental score for greedy TS candidate construction."""
    dim_order = {p: i for i, p in enumerate([INPUT_IMAGE_POSITION_DIM] + list(overlay_positions))}
    score = theta(f"U|{pos}|{int(idx)}")

    if feature_mode in {"input_pairwise", "full_pairwise"}:
        score += theta(_pair_key(INPUT_IMAGE_POSITION_DIM, image_idx, pos, idx, dim_order=dim_order))

    if feature_mode == "full_pairwise":
        for prev_pos, prev_idx in selected_overlay.items():
            score += theta(_pair_key(prev_pos, prev_idx, pos, idx, dim_order=dim_order))

    return float(score)


def _greedy_candidate_from_theta(
    rng: random.Random,
    theta: Any,
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
    image_position_idx: int,
    feature_mode: str,
    shuffle_order: bool = False,
) -> Dict[str, int]:
    """
    """
    out: Dict[str, int] = {INPUT_IMAGE_POSITION_DIM: int(image_position_idx)}
    image_position = _get_image_position_from_indices(out, pos_arms)
    forbidden = set(_forbidden_cells_for_image_position(
        image_position=image_position,
        input_footprint_shape=input_footprint_shape,
    ))

    for pos in overlay_positions:
        if overlay_dim_position(pos) in forbidden:
            out[pos] = int(forced_skip_indices[pos])

    available = [pos for pos in overlay_positions if overlay_dim_position(pos) not in forbidden]
    if shuffle_order:
        rng.shuffle(available)

    selected_overlay: Dict[str, int] = {}
    for pos in available:
        scores = []
        for idx in range(len(pos_arms[pos])):
            s = _local_pairwise_ts_score(
                theta=theta,
                image_idx=int(image_position_idx),
                pos=pos,
                idx=int(idx),
                selected_overlay=selected_overlay,
                overlay_positions=overlay_positions,
                feature_mode=feature_mode,
            )
            scores.append(s + rng.random() * 1e-9)
        best_idx = int(np.argmax(np.asarray(scores, dtype=np.float64)))
        out[pos] = best_idx
        selected_overlay[pos] = best_idx

    return _complete_joint_indices(
        rng=rng,
        idx_by_pos=out,
        pos_arms=pos_arms,
        overlay_positions=overlay_positions,
        input_footprint_shape=input_footprint_shape,
        forced_skip_indices=forced_skip_indices,
        resample_available=False,
    )


def _make_pairwise_ts_candidate_pool(
    rng: random.Random,
    theta: Any,
    records: Sequence[Dict[str, Any]],
    pos_arms: Dict[str, List[Arm]],
    overlay_positions: Sequence[str],
    search_dims: Sequence[str],
    input_footprint_shape: Tuple[int, int],
    forced_skip_indices: Dict[str, int],
    feature_mode: str,
) -> List[Dict[str, int]]:
    """
    """
    pool: List[Dict[str, int]] = []
    seen_local: Set[Tuple[Tuple[str, int], ...]] = set()

    def add_candidate(cand: Optional[Dict[str, int]]) -> None:
        if cand is None:
            return
        sig = _indices_sig(cand, search_dims)
        if sig not in seen_local:
            pool.append(cand)
            seen_local.add(sig)

    n_image_positions = len(pos_arms[INPUT_IMAGE_POSITION_DIM])
    for image_idx in range(n_image_positions):
        add_candidate(_greedy_candidate_from_theta(
            rng=rng,
            theta=theta,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
            image_position_idx=image_idx,
            feature_mode=feature_mode,
            shuffle_order=False,
        ))
        for _ in range(PAIRWISE_TS_GREEDY_RESTARTS):
            add_candidate(_greedy_candidate_from_theta(
                rng=rng,
                theta=theta,
                pos_arms=pos_arms,
                overlay_positions=overlay_positions,
                input_footprint_shape=input_footprint_shape,
                forced_skip_indices=forced_skip_indices,
                image_position_idx=image_idx,
                feature_mode=feature_mode,
                shuffle_order=True,
            ))

    best_rec = max(records, key=lambda r: float(r["reward"])) if records else None
    if best_rec is not None:
        for _ in range(PAIRWISE_TS_MUTATION_CANDIDATES):
            add_candidate(_mutate_joint_indices(
                rng=rng,
                base_idx=best_rec["idx_by_pos"],
                pos_arms=pos_arms,
                overlay_positions=overlay_positions,
                input_footprint_shape=input_footprint_shape,
                forced_skip_indices=forced_skip_indices,
                min_mutations=1,
                max_mutations=2,
            ))

    while len(pool) < PAIRWISE_TS_RANDOM_POOL_SIZE:
        add_candidate(_random_joint_indices(
            rng=rng,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
        ))
        if len(seen_local) >= PAIRWISE_TS_RANDOM_POOL_SIZE:
            break

    return pool


@dataclass
class SearchResult:
    idx_by_pos: Dict[str, int]
    image_position: str
    cfg: Dict[str, Arm]
    reward: float
    details: Dict[str, Any]
    trial: int
    evaluations: int
    input_footprint_shape: Tuple[int, int]
    image_positions: Tuple[str, ...]
    history: List[Dict[str, Any]]


def optimize_layout_exact(
    *,
    arms: Sequence[Arm],
    input_footprint_shape: Tuple[int, int],
    image_positions: Sequence[str],
    evaluate: Callable[[Dict[str, int], str, Dict[str, Arm], int], Tuple[float, Dict[str, Any]]],
    n_trials: int = N_TRIALS,
    ts_alpha: float = TS_ALPHA,
    ts_prior_lambda: float = TS_PRIOR_LAMBDA,
    ts_feature_mode: str = DEFAULT_FEATURE_MODE,
    seed: int = 2026,
    active_positions: Sequence[str] = ALL_POSITIONS,
) -> SearchResult:
    """Exact-RNG search loop used by both MOSAIC-S and MOSAIC-U.

    Candidate generation, tie-breaking jitter, mutation, unseen filtering, and
    fallback sampling intentionally match the reference MOSAIC-S implementation.
    The only pluggable component is layout evaluation.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if ts_alpha <= 0 or ts_prior_lambda <= 0:
        raise ValueError("ts_alpha and ts_prior_lambda must be > 0")
    if ts_feature_mode not in {"unary", "input_pairwise", "full_pairwise"}:
        raise ValueError(f"Unknown ts_feature_mode: {ts_feature_mode!r}")

    rng = random.Random(seed)
    cell_positions = tuple(active_positions)
    for pos in cell_positions:
        if pos not in ALL_POSITIONS:
            raise ValueError(f"Unknown overlay position: {pos}")
    overlay_positions = build_joint_overlay_dims(cell_positions)
    image_positions = tuple(image_positions)

    pos_arms: Dict[str, List[Arm]] = {}
    for dim in overlay_positions:
        render_type = overlay_dim_render_type(dim)
        typed_arms = [arm for arm in arms if (not arm.enabled) or arm.render_type == render_type]
        if not any(arm.enabled and arm.render_type == render_type for arm in typed_arms):
            raise ValueError(f"No {render_type} arms are available for joint optimization")
        pos_arms[dim] = filter_arms_for_position(
            typed_arms, overlay_dim_position(dim), include_empty_arm=False
        )
    pos_arms[INPUT_IMAGE_POSITION_DIM] = _build_image_position_arms(image_positions)
    for dim, arms_for_dim in pos_arms.items():
        if not arms_for_dim:
            raise ValueError(f"Search dimension {dim} has no available candidates")

    forced_skip_indices = _build_forced_skip_indices(overlay_positions)
    search_dims = (INPUT_IMAGE_POSITION_DIM,) + tuple(overlay_positions)
    seen_signatures: Set[Tuple[Tuple[str, int], ...]] = set()
    posterior: Dict[str, Dict[str, float]] = {}
    records: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    best_record: Optional[Dict[str, Any]] = None

    def pick_pairwise_ts_candidate() -> Tuple[Optional[Dict[str, int]], str, float]:
        theta = _make_theta_sampler(
            rng=rng,
            posterior=posterior,
            ts_alpha=ts_alpha,
            ts_prior_lambda=ts_prior_lambda,
        )
        pool = _make_pairwise_ts_candidate_pool(
            rng=rng,
            theta=theta,
            records=records,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            search_dims=search_dims,
            input_footprint_shape=input_footprint_shape,
            forced_skip_indices=forced_skip_indices,
            feature_mode=ts_feature_mode,
        )
        scores = [
            _score_features_with_theta(
                _extract_pairwise_ts_features(
                    idx_by_pos=c,
                    pos_arms=pos_arms,
                    overlay_positions=overlay_positions,
                    input_footprint_shape=input_footprint_shape,
                    feature_mode=ts_feature_mode,
                ),
                theta=theta,
            ) + rng.random() * 1e-9
            for c in pool
        ]
        cand = _select_unseen_best_candidate(pool, scores, search_dims, seen_signatures)
        if cand is None:
            return None, "pairwise_ts_no_unseen", float("nan")
        selected_score = float(max(scores)) if scores else float("nan")
        return cand, "pairwise_ts", selected_score

    max_unique = _max_unique_joint_candidates(
        pos_arms=pos_arms,
        overlay_positions=overlay_positions,
        image_positions=image_positions,
        input_footprint_shape=input_footprint_shape,
    )
    target_trials = min(int(n_trials), int(max_unique))

    for trial in range(1, target_trials + 1):
        cand, stage, sampled_model_score = pick_pairwise_ts_candidate()
        if cand is None:
            cand = _random_unseen_joint_candidate(
                rng=rng,
                pos_arms=pos_arms,
                overlay_positions=overlay_positions,
                search_dims=search_dims,
                input_footprint_shape=input_footprint_shape,
                forced_skip_indices=forced_skip_indices,
                seen_sigs=seen_signatures,
            )
            stage = "pairwise_ts_random_fallback_joint"
            sampled_model_score = float("nan")
        if cand is None:
            break

        sig_idx = _indices_sig(cand, search_dims)
        if sig_idx in seen_signatures:
            raise RuntimeError(f"Duplicate candidate signature evaluated: {sig_idx!r}")

        image_position = _get_image_position_from_indices(cand, pos_arms)
        cfg = _build_cfg_from_indices(cand, pos_arms, search_dims)
        reward, details = evaluate(dict(cand), image_position, cfg, trial)
        reward = float(reward)

        records.append({"idx_by_pos": dict(cand), "reward": reward})
        seen_signatures.add(sig_idx)

        features = _extract_pairwise_ts_features(
            idx_by_pos=cand,
            pos_arms=pos_arms,
            overlay_positions=overlay_positions,
            input_footprint_shape=input_footprint_shape,
            feature_mode=ts_feature_mode,
        )
        _update_pairwise_ts_posterior(
            posterior=posterior,
            features=features,
            reward=reward,
            ts_prior_lambda=ts_prior_lambda,
        )

        record = {
            "idx_by_pos": dict(cand),
            "image_position": image_position,
            "cfg": cfg,
            "reward": reward,
            "details": details,
            "trial": int(trial),
        }
        if best_record is None or reward > float(best_record["reward"]):
            best_record = record
        if trial == 1 or trial % 50 == 0 or trial == n_trials:
            best_reward = float(best_record["reward"])
            print(f"[trial {trial:04d}] reward={reward:.6f} best={best_reward:.6f}")

        history.append({
            "trial": int(trial),
            "stage": stage,
            "reward": reward,
            "sampled_model_score": sampled_model_score,
            "idx_by_pos": dict(cand),
            "num_features_in_layout": len(features),
        })

    if best_record is None:
        raise RuntimeError("Pairwise Thompson Sampling produced no candidate result")

    return SearchResult(
        idx_by_pos=dict(best_record["idx_by_pos"]),
        image_position=str(best_record["image_position"]),
        cfg=dict(best_record["cfg"]),
        reward=float(best_record["reward"]),
        details=dict(best_record["details"]),
        trial=int(best_record["trial"]),
        evaluations=len(records),
        input_footprint_shape=tuple(input_footprint_shape),
        image_positions=tuple(image_positions),
        history=history,
    )


def layout_to_dict(result: SearchResult) -> Dict[str, Any]:
    config: Dict[str, Dict[str, Any]] = {}
    for dim, arm in sorted(result.cfg.items()):
        config[dim] = {
            "position": overlay_dim_position(dim),
            "render_type": arm.render_type,
            "item_name": arm.item_name,
            "text": arm.text,
            "asset_path": arm.asset_path,
            "size_bin": arm.size_bin,
        }
    return {
        "input_image_position": result.image_position,
        "input_footprint_shape": list(result.input_footprint_shape),
        "idx_by_pos": {k: int(v) for k, v in result.idx_by_pos.items()},
        "config": config,
    }
