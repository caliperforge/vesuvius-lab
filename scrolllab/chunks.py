import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np


def each(root):
    for path in Path(root).rglob(".zarray"):
        meta = json.loads(path.read_text())
        if meta["filters"]:
            raise ValueError(f"{path}: filters are set")
        codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
        size = math.prod(meta["chunks"]) * np.dtype(meta["dtype"]).itemsize
        for chunk in path.parent.rglob("*"):
            if not (chunk.is_dir() or chunk.name.startswith(".")):
                yield codec, size, chunk


def _decodes(triple):
    codec, size, chunk = triple
    data = chunk.read_bytes()
    if codec is None:
        return len(data) == size
    try:
        codec.decode(data)
    except RuntimeError:
        return False
    return True


def bad(root):
    triples = list(each(root))
    with ThreadPoolExecutor(32) as executor:
        return [chunk for (_, _, chunk), ok in zip(triples, executor.map(_decodes, triples)) if not ok]
