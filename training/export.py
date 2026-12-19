"""Export a checkpoint to ONNX, quantise it, and check that both answer like PyTorch."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from training.model import LineRecognizer
from training.train import ROOT


def main() -> None:
    name = sys.argv[1]
    model = LineRecognizer()
    model.load_state_dict(torch.load(ROOT / f"{name}.pt", map_location="cpu"))
    model.eval()
    full, small = ROOT / f"{name}.onnx", ROOT / f"{name}.int8.onnx"
    torch.onnx.export(model, (torch.zeros(1, 1, 32, 320),), str(full), input_names=["line"],
                      output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"line": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "steps"}})  # fmt: skip
    # Only the LSTM and the linear layers: dynamic int8 convolutions are slower than float ones.
    quantize_dynamic(
        full, small, weight_type=QuantType.QInt8, op_types_to_quantize=["LSTM", "MatMul", "Gemm"]
    )
    for path in (full, small):
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        gap = 0.0
        for width in (64, 400, 1200):
            x = torch.rand(1, 1, 32, width)
            with torch.no_grad():
                expected = model(x).numpy()
            gap = max(
                gap, float(np.abs(session.run(None, {"line": x.numpy()})[0] - expected).max())
            )
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, largest logit gap {gap:.5f}")


if __name__ == "__main__":
    main()
