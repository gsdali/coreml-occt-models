"""stdin/stdout JSON bridge for FastVLM 1.5B hybrid inference.

FastVLM is a hybrid model: the vision encoder (fastvithd) is CoreML on
the Apple Neural Engine, and the language-model decoder is MLX on the
GPU. This bridge runs both and returns a text generation.

Unlike the other bridges, this one depends on `mlx-lm` and on a local
clone of https://github.com/apple/ml-fastvlm (for the prompt-templating
harness and the image preprocessing that the vision encoder expects).

Set `FASTVLM_REPO` to the path of a local ml-fastvlm checkout; the
bridge will import its `predict.py` helper. If unset, only the vision-
encoder half runs and the response includes `vision_tokens` for the
caller to feed into their own MLX decoder.

Request:
    {"image_path": "drawing.png",
     "prompt": "What is depicted?",                # optional; default tuned for drawings
     "max_tokens": 256}                            # optional

Response:
    {"ok": true,
     "generated_text": "...",
     "prompt_tokens": 512,
     "vision_ms": 17.2,
     "decode_ms": 412.1}
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from _common import artefacts_dir, fail, read_request, write_response

DEFAULT_PROMPT = (
    "Describe the engineering drawing: list views (top/front/side), "
    "visible dimensions, title block entries, and any standard annotations "
    "(GD&T symbols, tolerances, surface finish)."
)


def main() -> None:
    req = read_request()
    image_path = Path(req["image_path"]).resolve()
    prompt = req.get("prompt", DEFAULT_PROMPT)
    max_tokens = int(req.get("max_tokens", 256))

    try:
        import coremltools as ct  # type: ignore
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        fail(f"missing dependency: {exc}. Run `pip install coremltools pillow numpy`.")

    enc_pkg = artefacts_dir() / "fastvithd.mlpackage"
    if not enc_pkg.exists():
        fail(
            f"missing artefact {enc_pkg}. FastVLM is not pre-built by Apple; "
            "run scripts/export_fastvlm_vision.sh to produce it from the "
            "apple/FastVLM-1.5B safetensors checkpoint (see README)."
        )

    encoder = ct.models.MLModel(str(enc_pkg))
    img = Image.open(image_path).convert("RGB").resize((1024, 1024), Image.BILINEAR)

    t0 = time.perf_counter()
    enc_out = encoder.predict({"images": img})
    vision_ms = (time.perf_counter() - t0) * 1000
    vision_key = next(iter(enc_out))
    vision_tokens = np.asarray(enc_out[vision_key])

    fastvlm_repo = os.environ.get("FASTVLM_REPO")
    if not fastvlm_repo:
        write_response({
            "ok": True,
            "mode": "vision_encoder_only",
            "note": (
                "FASTVLM_REPO not set; returning raw vision tokens. Clone "
                "https://github.com/apple/ml-fastvlm and set FASTVLM_REPO to "
                "enable end-to-end text generation via MLX."
            ),
            "vision_ms": vision_ms,
            "vision_tokens_shape": list(vision_tokens.shape),
        })
        return

    # Delegate prompt-templating + MLX decoding to apple/ml-fastvlm.
    sys.path.insert(0, fastvlm_repo)
    try:
        import predict as fastvlm_predict  # type: ignore
    except ImportError as exc:
        fail(f"FASTVLM_REPO={fastvlm_repo} is not a valid ml-fastvlm checkout: {exc}")

    t0 = time.perf_counter()
    text = fastvlm_predict.generate(
        image=img,
        prompt=prompt,
        vision_tokens=vision_tokens,
        max_tokens=max_tokens,
    )
    decode_ms = (time.perf_counter() - t0) * 1000

    write_response({
        "ok": True,
        "mode": "end_to_end",
        "generated_text": text,
        "vision_ms": vision_ms,
        "decode_ms": decode_ms,
    })


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"{type(exc).__name__}: {exc}")
