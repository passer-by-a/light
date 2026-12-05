#!/usr/bin/env python3
"""Export the three frozen v1 members to ONNX (static 320, dynamic batch)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "submission_package" / "code"
if not CODE.is_dir():
    CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from model import build_model  # noqa: E402


def export_one(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    cfg["train"]["pretrained"] = False
    model = build_model(cfg)
    state = {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    dummy = torch.randn(2, 3, 320, 320)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={
            "images": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        ref = model(dummy).numpy()
    got = session.run(None, {"images": dummy.numpy()})[0]
    print(
        f"{ckpt_path.name} -> {out_path.name} | inputs="
        f"{[i.name + str(i.shape) for i in session.get_inputs()]} | "
        f"max|dp|={np.abs(ref - got).max():.3e} | "
        f"{out_path.stat().st_size / 2**20:.1f} MiB",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("d169_320_gs", "effv2m_320_gs", "cnx_s7_320_gs"):
        src = model_dir / f"{name}.pth"
        if not src.is_file():
            raise FileNotFoundError(src)
        export_one(src, out_dir / f"{name}.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
