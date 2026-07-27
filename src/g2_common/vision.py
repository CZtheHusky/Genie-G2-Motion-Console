from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageFrame:
    data: bytes | np.ndarray
    width: int
    height: int
    encoding: str
    timestamp_ns: int
