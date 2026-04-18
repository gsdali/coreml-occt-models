"""stdin/stdout JSON bridge for SAM2 tiny.

Request shape:
    {"image_path": "drawing.png",
     "points": [{"x": 512, "y": 512, "label": 1}, ...]}   # label: 1=fg, 0=bg

Response shape:
    {"ok": true,
     "mask_shape": [H, W],
     "mask_rle": "...",          # run-length encoded binary mask
     "score": 0.92}
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import artefacts_dir, fail, read_request, write_response


def rle_encode(flat: list[int]) -> str:
    """Minimal RLE: returns '<count>:<value>,<count>:<value>,...'."""
    if not flat:
        return ""
    parts: list[str] = []
    run_val = flat[0]
    run_len = 1
    for v in flat[1:]:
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
    points = req.get("points", [{"x": 0, "y": 0, "label": 1}])

    try:
        import coremltools as ct  # type: ignore
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        fail(f"missing dependency: {exc}. Run `pip install coremltools pillow numpy`.")

    art = artefacts_dir()
    enc_path = art / "SAM2TinyImageEncoderFLOAT16.mlpackage"
    prompt_path = art / "SAM2TinyPromptEncoderFLOAT16.mlpackage"
    dec_path = art / "SAM2TinyMaskDecoderFLOAT16.mlpackage"
    for p in (enc_path, prompt_path, dec_path):
        if not p.exists():
            fail(f"missing artefact {p}. Run scripts/download_artefacts.sh.")

    encoder = ct.models.MLModel(str(enc_path))
    prompt_enc = ct.models.MLModel(str(prompt_path))
    decoder = ct.models.MLModel(str(dec_path))

    img = Image.open(image_path).convert("RGB")
    src_w, src_h = img.size
    img_1024 = img.resize((1024, 1024), Image.BILINEAR)

    enc_out = encoder.predict({"image": img_1024})

    n = len(points)
    coords = np.zeros((1, n, 2), dtype=np.float32)
    labels = np.zeros((1, n), dtype=np.int32)
    for i, p in enumerate(points):
        coords[0, i, 0] = p["x"] * (1024.0 / src_w)
        coords[0, i, 1] = p["y"] * (1024.0 / src_h)
        labels[0, i] = int(p.get("label", 1))
    prompt_out = prompt_enc.predict({"points": coords, "labels": labels})

    dec_in = {
        "image_embedding": enc_out["image_embedding"],
        "feats_s0": enc_out["feats_s0"],
        "feats_s1": enc_out["feats_s1"],
        "sparse_embedding": prompt_out["sparse_embeddings"],
        "dense_embedding": prompt_out["dense_embeddings"],
    }
    dec_out = decoder.predict(dec_in)

    masks = np.asarray(dec_out["low_res_masks"])       # [1, 3, H, W]
    scores = np.asarray(dec_out["scores"]).flatten()   # [3]
    best = int(np.argmax(scores))
    best_mask = (masks[0, best] > 0).astype(np.uint8).flatten().tolist()

    write_response({
        "ok": True,
        "mask_shape": list(masks.shape[-2:]),
        "mask_rle": rle_encode(best_mask),
        "score": float(scores[best]),
    })


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"{type(exc).__name__}: {exc}")
