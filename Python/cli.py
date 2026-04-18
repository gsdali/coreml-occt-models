"""Unified CLI for the four bridges.

Usage:
    python -m coreml_occt_models segment <image.png> [--x 512 --y 512 --label 1]
    python -m coreml_occt_models embed <image.png> [--text "a gear"]
    python -m coreml_occt_models caption <image.png> [--prompt "..."]
    python -m coreml_occt_models layout <image.png>
    python -m coreml_occt_models versions   # prints pinned upstream commits

The CLI just assembles a JSON request and invokes the corresponding
bridge as a subprocess; bridges remain independently callable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

PINNED_UPSTREAM = {
    "apple/coreml-sam2-tiny":                  "6d04587b4937500c26afbdeeb9777a336efaeef6",
    "apple/coreml-mobileclip":                 "3e0a7bfb9fe83da8a3efaa3fd8f7df24214bb947",
    "apple/FastVLM-1.5B":                      "dd6608dfa0e17b050e1dde2856c3437fcba197ac",
    "apple/coreml-detr-semantic-segmentation": "7c771f8867a479d1441ac5fb0a8de31feea76bb6",
}


def run_bridge(script: str, payload: dict) -> None:
    p = subprocess.run(
        [sys.executable, str(HERE / script)],
        input=json.dumps(payload).encode(),
        check=False,
    )
    sys.exit(p.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(prog="coreml_occt_models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("segment", help="SAM2 tiny segmentation")
    p.add_argument("image")
    p.add_argument("--x", type=float, default=None)
    p.add_argument("--y", type=float, default=None)
    p.add_argument("--label", type=int, default=1)

    p = sub.add_parser("embed", help="MobileCLIP S2 image + optional text embedding")
    p.add_argument("image", nargs="?", default=None)
    p.add_argument("--text", action="append", default=[])

    p = sub.add_parser("caption", help="FastVLM 1.5B drawing captioning")
    p.add_argument("image")
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-tokens", type=int, default=256)

    p = sub.add_parser("layout", help="DETR ResNet-50 semantic segmentation")
    p.add_argument("image")

    sub.add_parser("versions", help="print pinned upstream commits")

    args = ap.parse_args()

    if args.cmd == "versions":
        print(json.dumps(PINNED_UPSTREAM, indent=2))
        return

    if args.cmd == "segment":
        img = Path(args.image)
        points = []
        if args.x is not None and args.y is not None:
            points.append({"x": args.x, "y": args.y, "label": args.label})
        else:
            from PIL import Image
            w, h = Image.open(img).size
            points.append({"x": w / 2, "y": h / 2, "label": 1})
        run_bridge("sam_bridge.py", {"image_path": str(img), "points": points})

    elif args.cmd == "embed":
        payload: dict = {}
        if args.image:
            payload["image_path"] = str(Path(args.image))
        if args.text:
            payload["texts"] = args.text
        run_bridge("mobileclip_bridge.py", payload)

    elif args.cmd == "caption":
        payload = {"image_path": str(Path(args.image)), "max_tokens": args.max_tokens}
        if args.prompt:
            payload["prompt"] = args.prompt
        run_bridge("fastvlm_bridge.py", payload)

    elif args.cmd == "layout":
        run_bridge("layout_bridge.py", {"image_path": str(Path(args.image))})


if __name__ == "__main__":
    main()
