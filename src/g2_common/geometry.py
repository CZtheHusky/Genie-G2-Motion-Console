from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


def _as_vec3(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"expected 3 values, got shape {arr.shape}")
    return arr


def normalize_quat(q: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(q), dtype=float)
    if arr.shape != (4,):
        raise ValueError(f"expected quaternion [x, y, z, w], got shape {arr.shape}")
    norm = np.linalg.norm(arr)
    if norm <= 0:
        raise ValueError("zero-length quaternion")
    return arr / norm


def quat_to_matrix(q: Iterable[float]) -> np.ndarray:
    x, y, z, w = normalize_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=float)


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    if r.shape != (3, 3):
        raise ValueError(f"expected 3x3 matrix, got shape {r.shape}")
    trace = float(np.trace(r))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s])
    else:
        i = int(np.argmax(np.diag(r)))
        if i == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = np.array([0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s])
        elif i == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = np.array([(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s])
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = np.array([(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s])
    return normalize_quat(q)


def slerp(q0: Iterable[float], q1: Iterable[float], t: float) -> np.ndarray:
    a = normalize_quat(q0)
    b = normalize_quat(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        return normalize_quat(a + t * (b - a))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize_quat(s0 * a + s1 * b)


@dataclass(frozen=True)
class Transform3D:
    translation: np.ndarray
    rotation: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "translation", _as_vec3(self.translation))
        rot = np.asarray(self.rotation, dtype=float)
        if rot.shape == (4,):
            rot = quat_to_matrix(rot)
        if rot.shape != (3, 3):
            raise ValueError(f"rotation must be quaternion or 3x3 matrix, got {rot.shape}")
        object.__setattr__(self, "rotation", rot)

    @classmethod
    def identity(cls) -> "Transform3D":
        return cls(np.zeros(3), np.eye(3))

    @classmethod
    def from_quat(cls, translation: Iterable[float], quat_xyzw: Iterable[float]) -> "Transform3D":
        return cls(_as_vec3(translation), quat_to_matrix(quat_xyzw))

    @classmethod
    def from_matrix(cls, matrix: Iterable[Iterable[float]]) -> "Transform3D":
        mat = np.asarray(matrix, dtype=float)
        if mat.shape != (4, 4):
            raise ValueError(f"expected 4x4 matrix, got {mat.shape}")
        return cls(mat[:3, 3], mat[:3, :3])

    def as_matrix(self) -> np.ndarray:
        mat = np.eye(4)
        mat[:3, :3] = self.rotation
        mat[:3, 3] = self.translation
        return mat

    def as_quat_xyzw(self) -> np.ndarray:
        return matrix_to_quat(self.rotation)

    def inverse(self) -> "Transform3D":
        r_inv = self.rotation.T
        return Transform3D(-(r_inv @ self.translation), r_inv)

    def __matmul__(self, other: "Transform3D") -> "Transform3D":
        return Transform3D(self.translation + self.rotation @ other.translation, self.rotation @ other.rotation)

    def interpolate(self, other: "Transform3D", t: float) -> "Transform3D":
        t = max(0.0, min(1.0, float(t)))
        pos = self.translation + t * (other.translation - self.translation)
        return Transform3D.from_quat(pos, slerp(self.as_quat_xyzw(), other.as_quat_xyzw(), t))

    def translated_local(self, offset_xyz: Iterable[float]) -> "Transform3D":
        return Transform3D(self.translation + self.rotation @ _as_vec3(offset_xyz), self.rotation)

    def distance_to(self, other: "Transform3D") -> float:
        return float(np.linalg.norm(self.translation - other.translation))

    def angle_to(self, other: "Transform3D") -> float:
        r = self.rotation.T @ other.rotation
        cos_theta = (float(np.trace(r)) - 1.0) * 0.5
        return math.acos(max(-1.0, min(1.0, cos_theta)))

    def to_dict(self) -> dict[str, list[float]]:
        return {"translation": self.translation.tolist(), "rotation_xyzw": self.as_quat_xyzw().tolist()}


def transform_from_gdk(transform: object) -> Transform3D:
    t = transform.translation
    q = transform.rotation
    return Transform3D.from_quat([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def pose_to_transform(pose: object) -> Transform3D:
    p = pose.position
    q = pose.orientation
    return Transform3D.from_quat([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
