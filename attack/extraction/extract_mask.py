"""Crop saved results using the original pixel coordinates of a template mask."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageChops


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def images_by_stem(folder):
    images = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in images:
                raise ValueError(f"Duplicate image stem: {images[path.stem]} and {path}")
            images[path.stem] = path
    return images


def extract_region(image_path, mask_path, output_path):
    if output_path.suffix.lower() != ".png":
        raise ValueError("Output must be a PNG file")
    if output_path.resolve() in {image_path.resolve(), mask_path.resolve()}:
        raise ValueError("Output must use a separate path")

    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        if image.size != mask.size:
            raise ValueError(f"Image size {image.size} does not match mask size {mask.size}")
        white = mask.convert("L").point([0] * 255 + [255])
        opaque = mask.convert("RGBA").getchannel("A").point([0] * 255 + [255])
        selected = ImageChops.multiply(white, opaque)
        box = selected.getbbox()
        if box is None:
            raise ValueError("Mask has no opaque white pixels")

        crop = image.crop(box).convert("RGBA")
        result = Image.composite(crop, Image.new("RGBA", crop.size), selected.crop(box))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)


def extract_batch(images_dir, masks_path, output_dir):
    if output_dir.resolve() in {images_dir.resolve(), masks_path.resolve()}:
        raise ValueError("Batch output must use a separate directory")

    images = images_by_stem(images_dir)
    if not images:
        raise ValueError(f"No images found in {images_dir}")
    shared_mask = masks_path if masks_path.is_file() else None
    masks = images_by_stem(masks_path) if shared_mask is None else {}
    if shared_mask is None and not masks:
        raise ValueError(f"No masks found in {masks_path}")

    extracted = 0
    for stem, image in images.items():
        mask = shared_mask or masks.get(stem)
        if mask is None:
            print(f"{image.name}: missing mask", file=sys.stderr)
            continue
        try:
            extract_region(image, mask, output_dir / f"{stem}.png")
            extracted += 1
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            print(f"{image.name}: {exc}", file=sys.stderr)
    print(f"Extracted {extracted} of {len(images)} images")
    return 0 if extracted == len(images) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Result image or directory")
    parser.add_argument("--masks", required=True, type=Path, help="Shared mask file or directory of matching masks")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG or batch output directory")
    args = parser.parse_args()

    try:
        if args.images.is_dir():
            return extract_batch(args.images, args.masks, args.output)
        extract_region(args.images, args.masks, args.output)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.exit(1, f"Extraction failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
