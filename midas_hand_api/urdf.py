"""Minimal URDF parsing and forward kinematics.

Only what the MIDAS Hand needs: a tree of ``revolute``, ``continuous`` and
``fixed`` joints, and the pose of a link given a joint configuration. Anything
else raises rather than being silently mishandled.

Pure numpy and the standard library, so this adds no dependency to the package.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

_SUPPORTED_JOINT_TYPES = frozenset({"revolute", "continuous", "fixed"})


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Return the rotation matrix for a URDF ``rpy`` triple.

    URDF uses fixed-axis roll-pitch-yaw, i.e. ``R = Rz(yaw) Ry(pitch) Rx(roll)``.
    """

    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_angle_to_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Rodrigues rotation about an arbitrary axis.

    The MIDAS joint axes are not axis-aligned (the finger flexion axis is
    ``[0.999644, 0.0266882, 0]`` and the thumb's is
    ``[-0.532844, 0.0683447, 0.843449]``), so a per-axis shortcut is wrong here.
    """

    a = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(a)
    if norm == 0.0:
        raise ValueError("Joint axis must be non-zero")
    a = a / norm
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def make_transform(rotation: np.ndarray, translation: Sequence[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = np.asarray(translation, dtype=np.float64)
    return t


@dataclass(frozen=True)
class UrdfJoint:
    """One URDF joint, with its fixed origin transform precomputed."""

    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # (4, 4) parent -> joint frame at zero
    axis: np.ndarray  # (3,) unit vector, zeros for fixed joints
    lower: Optional[float]
    upper: Optional[float]

    @property
    def is_actuated(self) -> bool:
        return self.type in ("revolute", "continuous")

    def transform(self, angle: float = 0.0) -> np.ndarray:
        """Return the parent -> child transform at ``angle`` radians."""
        if not self.is_actuated:
            return self.origin
        rot = make_transform(axis_angle_to_matrix(self.axis, float(angle)), (0, 0, 0))
        return self.origin @ rot


class UrdfModel:
    """A parsed URDF kinematic tree."""

    def __init__(self, joints: Iterable[UrdfJoint]) -> None:
        self.joints: Dict[str, UrdfJoint] = {j.name: j for j in joints}
        self._by_child: Dict[str, UrdfJoint] = {j.child: j for j in self.joints.values()}
        children = set(self._by_child)
        parents = {j.parent for j in self.joints.values()}
        roots = parents - children
        if len(roots) != 1:
            raise ValueError(f"Expected exactly one root link, found {sorted(roots)}")
        self.root_link: str = roots.pop()
        self._chain_cache: Dict[str, Tuple[UrdfJoint, ...]] = {}

    @classmethod
    def from_string(cls, xml: str) -> "UrdfModel":
        root = ET.fromstring(xml)
        joints = []
        for element in root.findall("joint"):
            name = element.get("name") or ""
            jtype = element.get("type") or ""
            if jtype not in _SUPPORTED_JOINT_TYPES:
                raise ValueError(
                    f"Joint {name!r} has unsupported type {jtype!r}; "
                    f"this parser handles {sorted(_SUPPORTED_JOINT_TYPES)}"
                )
            origin_el = element.find("origin")
            xyz = _floats(origin_el, "xyz", (0.0, 0.0, 0.0)) if origin_el is not None else (0.0, 0.0, 0.0)
            rpy = _floats(origin_el, "rpy", (0.0, 0.0, 0.0)) if origin_el is not None else (0.0, 0.0, 0.0)
            axis_el = element.find("axis")
            axis = np.asarray(
                _floats(axis_el, "xyz", (1.0, 0.0, 0.0)) if axis_el is not None else (1.0, 0.0, 0.0),
                dtype=np.float64,
            )
            if jtype in ("revolute", "continuous"):
                norm = np.linalg.norm(axis)
                if norm == 0.0:
                    raise ValueError(f"Joint {name!r} has a zero axis")
                axis = axis / norm
            else:
                axis = np.zeros(3)
            limit_el = element.find("limit")
            lower = upper = None
            if limit_el is not None:
                lower = _maybe_float(limit_el.get("lower"))
                upper = _maybe_float(limit_el.get("upper"))
            parent_el, child_el = element.find("parent"), element.find("child")
            if parent_el is None or child_el is None:
                raise ValueError(f"Joint {name!r} is missing a parent or child link")
            joints.append(
                UrdfJoint(
                    name=name,
                    type=jtype,
                    parent=parent_el.get("link") or "",
                    child=child_el.get("link") or "",
                    origin=make_transform(rpy_to_matrix(rpy), xyz),
                    axis=axis,
                    lower=lower,
                    upper=upper,
                )
            )
        if not joints:
            raise ValueError("URDF contains no joints")
        return cls(joints)

    @classmethod
    def from_file(cls, path: Path | str) -> "UrdfModel":
        return cls.from_string(Path(path).read_text(encoding="utf-8"))

    @property
    def actuated_joint_names(self) -> Tuple[str, ...]:
        return tuple(n for n, j in self.joints.items() if j.is_actuated)

    @property
    def links(self) -> Tuple[str, ...]:
        names = {self.root_link}
        for joint in self.joints.values():
            names.add(joint.parent)
            names.add(joint.child)
        return tuple(sorted(names))

    def chain_to(self, link: str) -> Tuple[UrdfJoint, ...]:
        """Return the joints from the root down to ``link``, root-first."""

        cached = self._chain_cache.get(link)
        if cached is not None:
            return cached
        if link != self.root_link and link not in self._by_child:
            raise KeyError(f"Unknown link {link!r}")
        chain = []
        current = link
        seen = set()
        while current in self._by_child:
            if current in seen:
                raise ValueError(f"Cycle in URDF tree at link {current!r}")
            seen.add(current)
            joint = self._by_child[current]
            chain.append(joint)
            current = joint.parent
        chain.reverse()
        result = tuple(chain)
        self._chain_cache[link] = result
        return result

    def link_pose(
        self,
        link: str,
        q: Optional[Mapping[str, float]] = None,
        *,
        base: Optional[str] = None,
    ) -> np.ndarray:
        """Return the 4x4 pose of ``link``, expressed in ``base`` (default root)."""

        q = q or {}
        pose = np.eye(4)
        for joint in self.chain_to(link):
            pose = pose @ joint.transform(q.get(joint.name, 0.0))
        if base is None or base == self.root_link:
            return pose
        base_pose = np.eye(4)
        for joint in self.chain_to(base):
            base_pose = base_pose @ joint.transform(q.get(joint.name, 0.0))
        return _invert(base_pose) @ pose

    def link_poses(
        self,
        q: Optional[Mapping[str, float]] = None,
        links: Optional[Sequence[str]] = None,
        *,
        base: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        targets = list(links) if links is not None else list(self.links)
        return {name: self.link_pose(name, q, base=base) for name in targets}


def _invert(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid transform without a general matrix inverse."""
    rotation = transform[:3, :3]
    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ transform[:3, 3]
    return inverse


def _floats(element, attribute: str, default) -> Tuple[float, ...]:
    raw = element.get(attribute) if element is not None else None
    if raw is None:
        return tuple(float(v) for v in default)
    return tuple(float(v) for v in raw.split())


def _maybe_float(value: Optional[str]) -> Optional[float]:
    return None if value is None else float(value)
