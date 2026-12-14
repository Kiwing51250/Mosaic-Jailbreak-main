import base64
from io import BytesIO


def image_name(path):
    if not isinstance(path, str):
        return ""
    name = path.strip().replace("\\", "/").rsplit("/", 1)[-1]
    return "" if name in (".", "..") or ":" in name or "\x00" in name else name


def has_image(path):
    return path.is_file() and path.stat().st_size > 0


def jpeg_data_url(image):
    with BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="JPEG")
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def percent(count, total):
    return 100 * count / total if total else None
