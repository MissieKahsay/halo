"""infra/compare_bf16.py: the BF16 mirror equals openai/gpt-oss-20b, tensor by tensor, and any difference is found."""

import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "infra" / "compare_bf16.py"
spec = importlib.util.spec_from_file_location("compare_bf16", SCRIPT)
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)

E, OUT, G = 2, 3, 2  # experts, output rows, groups of 32 input values: a [2, 3, 64] weight, transposed to [2, 64, 3]
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def bits(x: float) -> int:
    """A BF16 value's bits, from its float32 bits."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    assert b & 0xFFFF == 0
    return b >> 16


def write(d: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> Path:
    """A one-file safetensors checkpoint with its index."""
    d.mkdir()
    header, data, at = {}, b"", 0
    for name, (dtype, a) in tensors.items():
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        data, at = data + raw, at + len(raw)
    head = json.dumps(header).encode()
    (d / "model-1.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + data)
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model-1.safetensors")})
    )
    return d


@pytest.fixture
def pair(tmp_path):
    """openai's form (MXFP4 expert, BF16 rest) and the mirror's (all BF16), the mirror built value by value."""
    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 256, (E, OUT, G, 16), dtype=np.uint8)
    scales = rng.integers(120, 130, (E, OUT, G), dtype=np.uint8)
    mirror = np.zeros((E, G * 32, OUT), np.uint16)
    for e, o, g, j in np.ndindex(E, OUT, G, 16):
        byte, scale = int(blocks[e, o, g, j]), 2.0 ** (int(scales[e, o, g]) - 127)
        mirror[e, g * 32 + 2 * j, o] = bits(FP4[byte & 0x0F] * scale)  # the low nibble first
        mirror[e, g * 32 + 2 * j + 1, o] = bits(FP4[byte >> 4] * scale)
    norm = rng.integers(0, 2**16, (5,), dtype=np.uint16)
    x = "model.layers.0.mlp.experts.gate_up_proj"
    openai = {f"{x}_blocks": ("U8", blocks), f"{x}_scales": ("U8", scales), "norm.weight": ("BF16", norm)}
    return openai, {x: ("BF16", mirror), "norm.weight": ("BF16", norm.copy())}


def verdict(tmp_path, openai, mirror):
    return cb.compare(cb.Checkpoint(write(tmp_path / "o", openai)), cb.Checkpoint(write(tmp_path / "m", mirror)))


def test_the_mirror_equals_openai_dequantized_bit_for_bit(tmp_path, pair, capsys):
    r = verdict(tmp_path, *pair)
    x = "model.layers.0.mlp.experts.gate_up_proj"
    assert r["tensors"] == {x: "equal, dequantized", "norm.weight": "equal bytes"} and r["match"] is True
    assert cb.main([str(tmp_path / "o"), str(tmp_path / "m")]) == 0
    assert json.loads(capsys.readouterr().out)["counts"] == {"equal, dequantized": 1, "equal bytes": 1}


@pytest.mark.parametrize("change", ["one bit", "nibbles swapped", "not transposed", "norm", "extra", "missing"])
def test_any_difference_is_found(tmp_path, pair, change):
    openai, mirror = pair
    x = "model.layers.0.mlp.experts.gate_up_proj"
    w = mirror[x][1].copy()
    if change == "one bit":
        w[1, 40, 2] ^= 1
    elif change == "nibbles swapped":
        w = w.reshape(E, G * 16, 2, OUT)[:, :, ::-1].reshape(E, G * 32, OUT)
    elif change == "not transposed":
        w = w.transpose(0, 2, 1)
    mirror = {**mirror, x: ("BF16", w)}
    if change == "norm":
        mirror["norm.weight"] = ("BF16", mirror["norm.weight"][1] ^ np.uint16(1))
    elif change == "extra":
        mirror["lm_head.weight"] = ("BF16", np.zeros(3, np.uint16))
    elif change == "missing":
        del mirror["norm.weight"]
    r = verdict(tmp_path, openai, mirror)
    assert r["match"] is False and set(r["counts"]) - {"equal bytes", "equal, dequantized"}, r


def test_a_value_bf16_cannot_hold_is_refused():
    with pytest.raises(ValueError, match="not a BF16 value"):
        cb.bf16_bits(np.array([1 + 2**-10], np.float32))
