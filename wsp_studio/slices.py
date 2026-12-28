"""Read bounded windows from local safetensors shards. No model code is run."""

from __future__ import annotations

import json
import math
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_SIDE = 64
_MAX_SAFE_INTEGER = 2**53 - 1
_INTEGER_TYPES = {"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL"}
_SUPPORTED = _INTEGER_TYPES | {"F16", "BF16", "F32", "F64"}


class TensorInfo(TypedDict):
    name: str
    shape: list[int]
    dtype: str


class TensorSlice(TensorInfo):
    row: int
    col: int
    values: list[list[float]]


class SliceComparison(TypedDict):
    before: TensorSlice
    after: TensorSlice
    delta: list[list[float]]
    changed: int
    max_abs: float
    l2: float


@contextmanager
def _checkpoint(path: Path | str):
    import safetensors

    path = Path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular local safetensors file")
    with path.open("rb", buffering=0) as source:
        header_size = int.from_bytes(source.read(8), "little")
        if not 1 <= header_size <= MAX_HEADER_BYTES:
            raise ValueError("Missing or oversized safetensors header (maximum 16 MiB)")
        try:
            with safetensors.safe_open(path, framework="numpy") as checkpoint:
                yield checkpoint, source, header_size
        except safetensors.SafetensorError as exc:
            raise ValueError("Invalid safetensors file or tensor") from exc


def inventory(path: Path | str) -> list[TensorInfo]:
    """List tensor names, full shapes and storage dtypes in name order."""
    with _checkpoint(path) as (checkpoint, _, _):
        result = []
        for name in sorted(checkpoint.keys()):
            view = checkpoint.get_slice(name)
            result.append(TensorInfo(name=name, shape=view.get_shape(), dtype=view.get_dtype()))
        return result


def _bf16(source, header_size, name, shape, row_span, col_span):
    # Vanilla NumPy lacks bfloat16. The validated header locates contiguous
    # little-endian rows. Expanding the high half of an F32 is lossless.
    import numpy as np

    entry = json.loads(source.read(header_size))[name]
    start, end = entry["data_offsets"]
    if (entry["dtype"] != "BF16" or entry["shape"] != shape
            or end - start != 2 * math.prod(shape)):
        raise ValueError("Inconsistent BF16 tensor metadata")
    width = shape[-1]
    data = bytearray()
    for i in row_span:
        source.seek(8 + header_size + 2 * (i * width + col_span.start) + start)
        data.extend(source.read(2 * len(col_span)))
    if len(data) != 2 * len(row_span) * len(col_span):
        raise ValueError("Truncated BF16 tensor window")
    bits = np.frombuffer(data, dtype="<u2").astype(np.uint32)
    return (bits << 16).view(np.float32).reshape(len(row_span), len(col_span))


def read_slice(
    path: Path | str,
    name: str,
    *,
    row: int = 0,
    col: int = 0,
    rows: int = 8,
    cols: int = 8,
) -> TensorSlice:
    """Read up to 64 × 64 numbers, clipped to the tensor. Vectors have one row."""
    import numpy as np

    if not isinstance(name, str) or not name:
        raise ValueError("Specify a tensor name")
    if any(type(i) is not int or i < 0 for i in (row, col)):
        raise ValueError("row and col must be nonnegative integers")
    if any(type(n) is not int or not 1 <= n <= MAX_SIDE for n in (rows, cols)):
        raise ValueError(f"rows and cols must be integers from 1 to {MAX_SIDE}")
    with _checkpoint(path) as (checkpoint, source, header_size):
        if name not in checkpoint.keys():
            raise ValueError(f"Unknown tensor {name!r}")
        view = checkpoint.get_slice(name)
        shape, dtype = view.get_shape(), view.get_dtype()
        if len(shape) not in (1, 2):
            raise ValueError("Only vectors and matrices can be sliced")
        height, width = (1, shape[0]) if len(shape) == 1 else shape
        if row >= height or col >= width:
            raise ValueError("Window starts outside the tensor")
        if dtype not in _SUPPORTED:
            raise ValueError(f"Unsupported slice dtype {dtype}")
        r = range(row, min(row + rows, height))
        c = range(col, min(col + cols, width))
        if dtype == "BF16":
            values = _bf16(source, header_size, name, shape, r, c)
        elif len(shape) == 1:
            values = view[c.start:c.stop].reshape(1, len(c))
        else:
            values = view[r.start:r.stop, c.start:c.stop]
        if dtype in {"I64", "U64"} and (
            int(values.min()) < -_MAX_SAFE_INTEGER or int(values.max()) > _MAX_SAFE_INTEGER
        ):
            raise ValueError("Tensor window exceeds the safe integer range")
        if not np.isfinite(values).all():
            raise ValueError("Tensor window contains a nonfinite value")
        return TensorSlice(
            name=name, shape=shape, dtype=dtype, row=row, col=col,
            values=values.astype(np.float64).tolist(),
        )


def compare_slices(
    path: Path | str,
    other: Path | str,
    name: str,
    *,
    other_name: str | None = None,
    row: int = 0,
    col: int = 0,
    rows: int = 8,
    cols: int = 8,
) -> SliceComparison:
    """Return after minus before and window-only statistics for aligned tensors."""
    window = dict(row=row, col=col, rows=rows, cols=cols)
    before = read_slice(path, name, **window)
    after = read_slice(other, name if other_name is None else other_name, **window)
    if before["shape"] != after["shape"]:
        raise ValueError("Comparison requires matching full tensor shapes")
    delta = [
        [y - x for x, y in zip(left, right, strict=True)]
        for left, right in zip(before["values"], after["values"], strict=True)
    ]
    differences = [d for line in delta for d in line]
    l2 = math.hypot(*differences)
    if not math.isfinite(l2):
        raise ValueError("Nonfinite difference or L2 norm")
    max_abs = max(map(abs, differences))
    if (before["dtype"] in _INTEGER_TYPES and after["dtype"] in _INTEGER_TYPES
            and max_abs > _MAX_SAFE_INTEGER):
        raise ValueError("Difference exceeds the safe integer range")
    return SliceComparison(
        before=before, after=after, delta=delta, l2=l2,
        max_abs=max_abs, changed=sum(d != 0 for d in differences),
    )
