"""stdin/stdout JSON bridge for MobileCLIP S2 image + text embedding.

Request shape (either image_path, texts, or both):
    {"image_path": "drawing.png",
     "texts": ["mechanical drawing of a gear", "photograph of a cat"]}

Response:
    {"ok": true,
     "image_embedding": [0.12, ...],              # unit-normalised, dim=~512
     "text_embeddings": [[0.01, ...], [...]],
     "similarities": [0.27, -0.01]}               # cosine per text
"""

from __future__ import annotations

from pathlib import Path

from _common import artefacts_dir, fail, read_request, write_response


def _unit(vec):
    import numpy as np
    vec = np.asarray(vec, dtype=np.float32).flatten()
    n = float(np.linalg.norm(vec))
    return (vec / n if n > 0 else vec).tolist()


def main() -> None:
    req = read_request()
    image_path = req.get("image_path")
    texts = req.get("texts", [])

    try:
        import coremltools as ct  # type: ignore
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        fail(f"missing dependency: {exc}. Run `pip install coremltools pillow numpy open_clip_torch`.")

    art = artefacts_dir()
    img_pkg = art / "mobileclip_s2_image.mlpackage"
    txt_pkg = art / "mobileclip_s2_text.mlpackage"

    response: dict = {"ok": True}

    image_emb = None
    if image_path:
        if not img_pkg.exists():
            fail(f"missing artefact {img_pkg}. Run scripts/download_artefacts.sh.")
        encoder = ct.models.MLModel(str(img_pkg))
        img = Image.open(image_path).convert("RGB").resize((256, 256), Image.BILINEAR)
        out = encoder.predict({"image": img})
        key = next(iter(out))
        image_emb = _unit(out[key])
        response["image_embedding"] = image_emb

    text_embs: list[list[float]] = []
    if texts:
        if not txt_pkg.exists():
            fail(f"missing artefact {txt_pkg}. Run scripts/download_artefacts.sh.")
        try:
            import open_clip  # type: ignore
        except ImportError:
            fail("text embedding requires open_clip_torch for tokenization; "
                 "`pip install open_clip_torch`.")
        tokenizer = open_clip.get_tokenizer("ViT-B-16")  # CLIP BPE; context 77
        text_enc = ct.models.MLModel(str(txt_pkg))
        for t in texts:
            tokens = tokenizer([t]).numpy().astype(np.int32)  # [1, 77]
            out = text_enc.predict({"text": tokens})
            key = next(iter(out))
            text_embs.append(_unit(out[key]))
        response["text_embeddings"] = text_embs

    if image_emb is not None and text_embs:
        img_vec = np.asarray(image_emb, dtype=np.float32)
        sims = [float(np.dot(img_vec, np.asarray(t, dtype=np.float32))) for t in text_embs]
        response["similarities"] = sims

    write_response(response)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"{type(exc).__name__}: {exc}")
