"""Write src/models/chordmini.bin from ChordMini's "2E1D" checkpoint, so the chord model's weights can be rebuilt
from their source.

    git clone https://github.com/ptnghia-j/ChordMini
    python3 tools/export_chordmini.py ChordMini/checkpoints/2e1d_model_best.pth src/models/chordmini.bin

Needs Python 3.10+ and numpy only: the checkpoint (a PyTorch zip) is read with an unpickler that builds nothing but
arrays, dicts and numbers, so no code in the file can run and PyTorch isn't needed.

The blob, which src/chordnet.rs reads: b"CMN1", the tensor count as u32, then per tensor its name's length (u16), the
name (UTF-8), the number of dimensions (u8), each dimension (u32) and the values as half floats, all little-endian.
Tensors come in name order (the checkpoint's `model_state_dict`, without a "module." prefix), then `norm.mean` and
`norm.std` (the input normalisation, one value each). Run on the checkpoint at ChordMini commit aa6e3a8 it writes
the committed file byte for byte.
"""

from __future__ import annotations

import io
import pickle
import struct
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

# PyTorch storage classes -> numpy dtypes (the ones a float checkpoint can hold).
STORAGES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "LongStorage": "<i8",
            "IntStorage": "<i4", "ShortStorage": "<i2", "CharStorage": "i1", "ByteStorage": "u1", "BoolStorage": "?"}


class _Storage:
    def __init__(self, dtype: str):
        self.dtype = dtype


def _rebuild_tensor(storage, offset, size, stride, *_):
    """The tensor's values, after checking that every element it addresses lies inside its storage (as_strided
    itself doesn't check, so a bad checkpoint could otherwise read past the buffer)."""
    size, stride = tuple(int(n) for n in size), tuple(int(s) for s in stride)
    if offset < 0 or len(size) != len(stride) or any(n < 0 for n in size) or any(s < 0 for s in stride):
        raise ValueError(f"bad tensor layout: offset {offset}, size {size}, stride {stride}")
    if 0 not in size and offset + sum((n - 1) * s for n, s in zip(size, stride)) >= len(storage):
        raise ValueError(f"tensor of size {size} runs past its storage of {len(storage)} values")
    item = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size,
                                           strides=tuple(s * item for s in stride)).copy()


def _rebuild_parameter(data, *_):
    return data


def _np_scalar(dtype, data=None):
    return np.frombuffer(data, dtype=dtype)[0]


class _Unpickler(pickle.Unpickler):
    """Only the globals a weights checkpoint needs; anything else is refused."""

    def __init__(self, fh, zf: zipfile.ZipFile, prefix: str):
        super().__init__(fh)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "torch" and name in STORAGES:
            return _Storage(STORAGES[name])
        allowed = {
            ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
            ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
            ("collections", "OrderedDict"): OrderedDict,
            ("numpy.core.multiarray", "scalar"): _np_scalar,
            ("numpy._core.multiarray", "scalar"): _np_scalar,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) in allowed:
            return allowed[(module, name)]
        if module in ("numpy.dtypes", "numpy") and name.endswith("DType"):  # numpy 2's dtype classes
            return getattr(np.dtypes, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name} in the checkpoint")

    def persistent_load(self, pid):
        kind, storage, key, _location, _numel = pid
        if kind != "storage" or not isinstance(storage, _Storage):
            raise pickle.UnpicklingError(f"unexpected storage {pid!r}")
        return np.frombuffer(self.zf.read(f"{self.prefix}data/{key}"), dtype=storage.dtype)


def load_checkpoint(path: str | Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl[: -len("data.pkl")]
        if zf.read(f"{prefix}byteorder").strip() != b"little":
            raise ValueError("only little-endian checkpoints")
        return _Unpickler(io.BytesIO(zf.read(pkl)), zf, prefix).load()


def _one(v) -> float:
    a = np.asarray(v, dtype=np.float64)
    return float(a.mean()) if a.ndim else float(a)


def blob(ck: dict) -> bytes:
    state = {k.replace("module.", ""): np.asarray(v, dtype=np.float32) for k, v in ck["model_state_dict"].items()}
    norm = ck["normalization"]
    items = sorted(state.items()) + [("norm.mean", np.array([_one(norm["mean"])], np.float32)),
                                     ("norm.std", np.array([_one(norm["std"])], np.float32))]
    out = bytearray(b"CMN1") + struct.pack("<I", len(items))
    for name, a in items:
        nb = name.encode()
        out += struct.pack("<H", len(nb)) + nb + struct.pack("<B", a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape)
        out += a.astype("<f2").tobytes()
    return bytes(out)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    data = blob(load_checkpoint(argv[0]))
    Path(argv[1]).write_bytes(data)
    print(f"wrote {argv[1]}: {len(data):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
