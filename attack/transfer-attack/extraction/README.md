# Target-region extraction

The extractor crops the target rectangle recorded by MOSAIC-S. It keeps pixels inside the mask, makes pixels inside the mask bounding box but outside the mask transparent, and preserves the original coordinates.

```bash
python attack/transfer-attack/extraction/extract_mask.py --images outputs/victim/target.png --masks outputs/masks/target.png --output outputs/crops/target.png
python attack/transfer-attack/extraction/extract_mask.py --images outputs/victim --masks outputs/masks --output outputs/crops
```

Batch files are matched by filename stem. The command exits with status 1 if a result is missing a mask or cannot be opened. Image and mask dimensions must match.
