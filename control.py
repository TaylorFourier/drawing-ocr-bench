"""Run the optional PP-OCRv6 subnormal-weight control on a temporary copy."""

import argparse
import json
import tempfile
from pathlib import Path

from benchmark import run
from models import HASHES, PP, verify


def make_control(source, dest):
    import numpy as np
    import onnx
    from onnx import TensorProto, numpy_helper

    verify(source, HASHES[PP])
    net = onnx.load(source)
    total = changed = 0
    for tensor in net.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        subnormal = (values != 0) & (np.abs(values) < np.finfo(np.float32).tiny)
        total += values.size
        if subnormal.any():
            changed += int(subnormal.sum())
            replacement = values.copy()
            replacement[subnormal] = 0
            tensor.CopyFrom(numpy_helper.from_array(replacement, tensor.name))
    if changed != 197046:
        raise RuntimeError(
            f"Unexpected subnormal count {changed}. Run in a fresh process with gradual underflow."
        )
    onnx.save(net, dest)
    return {"onnx": onnx.__version__, "float32_values": total, "zeroed": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("rerun/control"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "control.onnx"
        counts = make_control(args.models / PP, path)
        print(counts, flush=True)
        run(args.models, args.out, 3, control_path=path)
    (args.out / "initializers.json").write_text(json.dumps(counts, indent=2) + "\n")
