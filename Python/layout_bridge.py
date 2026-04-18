"""stdin/stdout JSON bridge for DETR ResNet-50 semantic segmentation.

Request:
    {"image_path": "drawing.png"}

Response:
    {"ok": true,
     "class_map_shape": [H, W],
     "class_map_rle": "...",       # RLE-encoded class indices
     "unique_classes": [0, 7, 15]}
"""

from __future__ import annotations

from pathlib import Path

from _common import artefacts_dir, fail, read_request, write_response


def rle_encode(flat) -> str:
    if len(flat) == 0:
        return ""
    parts: list[str] = []
    run_val = int(flat[0])
    run_len = 1
    for v in flat[1:]:
        v = int(v)
        if v == run_val:
            run_len += 1
        else:
            parts.append(f"{run_len}:{run_val}")
            run_val, run_len = v, 1
    parts.append(f"{run_len}:{run_val}")
    return ",".join(parts)


def main() -> None:
    req = read_request()
    image_path = Path(req["image_path"]).resolve()

    try:
        import coremltools as ct  # type: ignore
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        fail(f"missing dependency: {exc}. Run `pip install coremltools pillow numpy`.")

    pkg = artefacts_dir() / "DETRResnet50SemanticSegmentationF16.mlpackage"
    if not pkg.exists():
        fail(f"missing artefact {pkg}. Run scripts/download_artefacts.sh.")

    model = ct.models.MLModel(str(pkg))

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    shorter = min(w, h)
    scale = 448.0 / shorter
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - 448) // 2
    top = (new_h - 448) // 2
    img = img.crop((left, top, left + 448, top + 448))

    out = model.predict({"image": img})
    key = next(iter(out))
    class_map = np.asarray(out[key]).astype(np.int32).squeeze()

    flat = class_map.flatten().tolist()
    write_response({
        "ok": True,
        "class_map_shape": list(class_map.shape),
        "class_map_rle": rle_encode(flat),
        "unique_classes": sorted({int(v) for v in flat}),
    })


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"{type(exc).__name__}: {exc}")
