"""The BF16 checkpoint training starts from is the track's model, tensor by tensor.

    .venv/bin/python infra/compare_bf16.py OPENAI_DIR UNSLOTH_DIR > runs/d6/compare.json

OPENAI_DIR holds openai/gpt-oss-20b's safetensors, UNSLOTH_DIR unsloth/gpt-oss-20b-BF16's, each with its
model.safetensors.index.json. A tensor openai stores in BF16 must be the same bytes in the mirror. An expert weight
openai stores in MXFP4 (`<name>_blocks` and `<name>_scales`) must equal the mirror's `<name>` once dequantized as
transformers does: each byte of a block holds two FP4 (e2m1) values, the low nibble first; a block's 32 values are
multiplied by 2 ** (its scale - 127); the result, [experts, out, in], is transposed to [experts, in, out]. Every such
value is a BF16 value, so the comparison is exact, bit for bit. The mirror may hold no other tensor. The output names
each tensor and its verdict, and ends with the count of each; the exit code is 0 only if every tensor matches.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
DTYPES = {"BF16": np.uint16, "U8": np.uint8}  # BF16 compared as its bits


class Checkpoint:
    """A safetensors checkpoint's tensors, read in place."""

    def __init__(self, d: Path):
        index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.where: dict[str, tuple[Path, dict, int]] = {}
        for f in sorted(set(index.values())):
            path = d / f
            with path.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for name, t in header.items():
                if name != "__metadata__":
                    self.where[name] = (path, t, 8 + n)
        if set(self.where) != set(index):
            raise SystemExit(f"{d}: the index and the files name different tensors")

    def dtype(self, name: str) -> str:
        return self.where[name][1]["dtype"]

    def get(self, name: str) -> np.ndarray:
        path, t, start = self.where[name]
        a, b = t["data_offsets"]
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=start + a, shape=(b - a,))
        return mm.view(DTYPES[t["dtype"]]).reshape(t["shape"])


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 values that are BF16 values, as BF16 bits; refuses any that are not."""
    bits = x.astype(np.float32).view(np.uint32)
    if np.any(bits & 0xFFFF):
        raise ValueError("a dequantized value is not a BF16 value")
    return (bits >> 16).astype(np.uint16)


def dequantize(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """MXFP4 [..., G, 16] bytes and [..., G] scales to float32 [..., G * 32], as transformers'
    convert_moe_packed_tensors does."""
    values = np.empty((*blocks.shape[:-1], 32), np.float32)
    values[..., 0::2] = FP4[blocks & 0x0F]
    values[..., 1::2] = FP4[blocks >> 4]
    values = np.ldexp(values, scales.astype(np.int32)[..., None] - 127)
    return values.reshape(*blocks.shape[:-2], -1)


def compare(openai: Checkpoint, mirror: Checkpoint) -> dict:
    tensors, used = {}, set()
    for name in sorted(openai.where):
        if name.endswith("_scales"):
            continue
        if name.endswith("_blocks"):
            base = name.removesuffix("_blocks")
            used.add(base)
            if base not in mirror.where:
                tensors[base] = "missing from the mirror"
                continue
            want = mirror.get(base)
            ok = True
            for e in range(want.shape[0]):  # one expert at a time: [out, in] dequantized, transposed to [in, out]
                got = bf16_bits(dequantize(openai.get(name)[e], openai.get(base + "_scales")[e]).T)
                ok = ok and got.shape == want[e].shape and np.array_equal(got, want[e])
            tensors[base] = "equal, dequantized" if ok else "DIFFERENT"
            continue
        used.add(name)
        if name not in mirror.where:
            tensors[name] = "missing from the mirror"
        elif openai.dtype(name) != mirror.dtype(name) or openai.get(name).shape != mirror.get(name).shape:
            tensors[name] = "DIFFERENT dtype or shape"
        else:
            tensors[name] = "equal bytes" if np.array_equal(openai.get(name), mirror.get(name)) else "DIFFERENT"
    for name in sorted(set(mirror.where) - used):
        tensors[name] = "only in the mirror"
    counts: dict[str, int] = {}
    for v in tensors.values():
        counts[v] = counts.get(v, 0) + 1
    return {"tensors": tensors, "counts": counts, "match": set(counts) <= {"equal bytes", "equal, dequantized"}}


def main(argv: list[str] | None = None) -> int:
    openai_dir, mirror_dir = map(Path, argv if argv is not None else sys.argv[1:])
    result = compare(Checkpoint(openai_dir), Checkpoint(mirror_dir))
    print(json.dumps({"openai": str(openai_dir), "mirror": str(mirror_dir), **result}, indent=2))
    return 0 if result["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
