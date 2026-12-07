"""
Pure-numpy kinematic & static model built straight from the URDF.

Why: v9 evaluated FK by teleporting the PyBullet robot (resetJointState + getLinkState) for every
finite-difference probe of the IK - ~100 PyBullet round-trips per control tick, and it briefly
disturbed the displayed simulation. This model gives the *same* numbers (verified against PyBullet
in tests/test_kinematics.py) at a fraction of the cost, plus things PyBullet doesn't give cheaply:

* analytic geometric Jacobians for any frame
* lumped segment masses -> gravity holding torque of every joint in ~20 us (shoulder load!)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ------------------------------------------------------------------------- small SE(3) helpers
def rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def axis_angle_R(axis: np.ndarray, q: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(q), np.sin(q)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.cross is ~10x slower for tiny arrays (axis normalisation overhead); this broadcasts the same way."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _parse_vec(s: Optional[str], n: int = 3) -> np.ndarray:
    if not s:
        return np.zeros(n)
    return np.array([float(v) for v in s.split()], dtype=np.float64)


@dataclass
class URDFLink:
    name: str
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class URDFJoint:
    name: str
    jtype: str
    parent: str
    child: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float = -np.pi
    upper: float = np.pi


class URDFTree:
    def __init__(self, urdf_path: str):
        root = ET.parse(urdf_path).getroot()
        self.links: Dict[str, URDFLink] = {}
        self.joints: Dict[str, URDFJoint] = {}
        for l in root.findall("link"):
            link = URDFLink(l.attrib["name"])
            inertial = l.find("inertial")
            if inertial is not None:
                m = inertial.find("mass")
                o = inertial.find("origin")
                link.mass = float(m.attrib["value"]) if m is not None else 0.0
                link.com = _parse_vec(o.attrib.get("xyz")) if o is not None else np.zeros(3)
            self.links[link.name] = link
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = _parse_vec(o.attrib.get("xyz")) if o is not None else np.zeros(3)
            rpy = _parse_vec(o.attrib.get("rpy")) if o is not None else np.zeros(3)
            ax_el = j.find("axis")
            axis = _parse_vec(ax_el.attrib.get("xyz")) if ax_el is not None else np.array([1.0, 0.0, 0.0])
            n = np.linalg.norm(axis)
            axis = axis / n if n > 0 else axis
            lim = j.find("limit")
            lo = float(lim.attrib.get("lower", -np.pi)) if lim is not None else -np.pi
            hi = float(lim.attrib.get("upper", np.pi)) if lim is not None else np.pi
            self.joints[j.attrib["name"]] = URDFJoint(
                j.attrib["name"], j.attrib["type"], j.find("parent").attrib["link"],
                j.find("child").attrib["link"], make_T(rpy_to_R(*rpy), xyz), axis, lo, hi)
        self.child_joint_of: Dict[str, URDFJoint] = {jt.child: jt for jt in self.joints.values()}
        children = {jt.child for jt in self.joints.values()}
        roots = [n for n in self.links if n not in children]
        self.root_link = roots[0]

    def fixed_chain(self, ancestor: str, link: str) -> np.ndarray:
        """v12.14: transform ancestor -> link with every movable joint on the way held at 0."""
        T = np.eye(4)
        chain = []
        cur = link
        while cur != ancestor:
            jt = self.child_joint_of.get(cur)
            if jt is None:
                raise ValueError(f"{ancestor} is not an ancestor of {link}")
            chain.append(jt)
            cur = jt.parent
        for jt in reversed(chain):
            T = T @ jt.T_origin
        return T

    def path_to(self, link: str) -> List[URDFJoint]:
        path = []
        while link in self.child_joint_of:
            jt = self.child_joint_of[link]
            path.append(jt)
            link = jt.parent
        return path[::-1]

    def fk_all(self, q: Dict[str, float]) -> Dict[str, np.ndarray]:
        """World transform of every link (joints not in q are held at 0). Used for tests / visuals."""
        out = {self.root_link: np.eye(4)}
        pending = list(self.joints.values())
        while pending:
            rest = []
            for jt in pending:
                if jt.parent not in out:
                    rest.append(jt)
                    continue
                T = out[jt.parent] @ jt.T_origin
                if jt.jtype in ("revolute", "continuous"):
                    T = T @ make_T(axis_angle_R(jt.axis, float(q.get(jt.name, 0.0))), np.zeros(3))
                elif jt.jtype == "prismatic":             # v12.14: linear rail (P1)
                    T = T @ make_T(np.eye(3), jt.axis * float(q.get(jt.name, 0.0)))
                out[jt.child] = T
            if len(rest) == len(pending):
                break
            pending = rest
        return out


class ArmModel:
    """
    Serial arm model for the 5 actuated joints + named tip frames (tcp_link, camera_link, ...).

    All frames rigidly attached after joint k (incl. the whole gripper with its finger joints at 0) are
    lumped into one (mass, CoM) per segment so gravity torques are a 5-term sum.
    """

    def __init__(self, urdf_path: str, active_joints: Sequence[str],
                 mass_overrides: Optional[Dict[str, float]] = None):
        self.tree = URDFTree(urdf_path)
        self.active = list(active_joints)
        self.n = len(self.active)
        if mass_overrides:
            for link, m in mass_overrides.items():
                if link in self.tree.links:
                    self.tree.links[link].mass = float(m)

        # Each active joint: fixed transform from the previous active joint's child frame -> this joint frame
        self._pre: List[np.ndarray] = []
        self._axis: List[np.ndarray] = []
        prev_child = self.tree.root_link
        for name in self.active:
            jt = self.tree.joints[name]
            T = self._fixed_between(prev_child, jt.parent) @ jt.T_origin
            self._pre.append(T)
            self._axis.append(jt.axis.copy())
            prev_child = jt.child
        self._last_child = prev_child

        self._tips: Dict[str, Tuple[int, np.ndarray]] = {}
        self._build_lumped_segments()

    # ---------------------------------------------------------------- construction helpers
    def _fixed_between(self, ancestor: str, link: str) -> np.ndarray:
        """Transform ancestor->link through joints that must all be non-active (held at 0)."""
        T = np.eye(4)
        chain = []
        cur = link
        while cur != ancestor:
            jt = self.tree.child_joint_of.get(cur)
            if jt is None:
                raise ValueError(f"{ancestor} is not an ancestor of {link}")
            if jt.name in self.active:
                raise ValueError(f"Active joint {jt.name} between {ancestor} and {link}")
            chain.append(jt)
            cur = jt.parent
        for jt in reversed(chain):
            T = T @ jt.T_origin  # non-active movable joints held at q=0
        return T

    def _owner(self, link: str) -> Tuple[int, str]:
        """Index of the nearest active ancestor joint (-1 = base) and that joint's child link."""
        cur = link
        while cur in self.tree.child_joint_of:
            jt = self.tree.child_joint_of[cur]
            if jt.name in self.active:
                return self.active.index(jt.name), jt.child
            cur = jt.parent
        return -1, self.tree.root_link

    def tip(self, link: str) -> Tuple[int, np.ndarray]:
        if link not in self._tips:
            idx, owner_child = self._owner(link)
            self._tips[link] = (idx, self._fixed_between(owner_child, link))
        return self._tips[link]

    def _build_lumped_segments(self):
        m = np.zeros(self.n + 1)
        c = np.zeros((self.n + 1, 3))
        for name, link in self.tree.links.items():
            if link.mass <= 0:
                continue
            idx, owner_child = self._owner(name)
            T = self._fixed_between(owner_child, name)
            p = (T @ np.append(link.com, 1.0))[:3]
            m[idx + 1] += link.mass
            c[idx + 1] += link.mass * p
        for k in range(self.n + 1):
            if m[k] > 0:
                c[k] /= m[k]
        self.seg_mass = m[1:]   # segment k = everything rigidly after active joint k
        self.seg_com = c[1:]    # in joint k's child-link frame
        self.base_mass = m[0]

    # ---------------------------------------------------------------- kinematics
    def joint_frames(self, q: Sequence[float]) -> List[np.ndarray]:
        """World transform of each active joint's CHILD link frame (after rotation)."""
        frames = []
        R = np.eye(3)
        p = np.zeros(3)
        for k in range(self.n):
            pre = self._pre[k]
            p = p + R @ pre[:3, 3]
            R = R @ pre[:3, :3] @ self._rot(k, float(q[k]))
            T = np.empty((4, 4))
            T[:3, :3] = R
            T[:3, 3] = p
            T[3] = (0.0, 0.0, 0.0, 1.0)
            frames.append(T)
        return frames

    def _rot(self, k: int, q: float) -> np.ndarray:
        ax = self._axis[k]
        c, s = np.cos(q), np.sin(q)
        if ax[0] == 1.0:
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if ax[2] == 1.0:
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        if ax[1] == 1.0:
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return axis_angle_R(ax, q)

    def frame(self, q: Sequence[float], link: str, frames: Optional[List[np.ndarray]] = None) -> np.ndarray:
        idx, T_rel = self.tip(link)
        if idx < 0:
            return T_rel.copy()
        frames = frames if frames is not None else self.joint_frames(q)
        return frames[idx] @ T_rel

    def joint_axes_world(self, frames: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """(origins [n,3], axes [n,3]) of active joints in world."""
        o = np.array([F[:3, 3] for F in frames])
        a = np.array([F[:3, :3] @ self._axis[k] for k, F in enumerate(frames)])
        return o, a

    def jacobian_pos(self, q: Sequence[float], link: str, cols: Optional[Sequence[int]] = None,
                     frames: Optional[List[np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Linear-velocity Jacobian of `link` origin. Returns (J [3,len(cols)], p)."""
        frames = frames if frames is not None else self.joint_frames(q)
        p = self.frame(q, link, frames)[:3, 3]
        o, a = self.joint_axes_world(frames)
        idx, _ = self.tip(link)
        cols = list(range(self.n)) if cols is None else list(cols)
        J = np.zeros((3, len(cols)))
        for c_i, k in enumerate(cols):
            if k <= idx:
                J[:, c_i] = cross(a[k], p - o[k])
        return J, p

    # ---------------------------------------------------------------- statics
    def gravity_torques(self, q: Sequence[float], payload_kg: float = 0.0,
                        payload_link: str = "tcp_link", g: float = 9.81,
                        frames: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Holding torque [N*m] each joint motor must deliver (about its +axis) to keep the arm static.
        Same sign convention as pybullet.calculateInverseDynamics(q, 0, 0).
        """
        frames = frames if frames is not None else self.joint_frames(q)
        o, a = self.joint_axes_world(frames)
        coms = np.array([(frames[k] @ np.append(self.seg_com[k], 1.0))[:3] for k in range(self.n)])
        masses = self.seg_mass.copy()
        if payload_kg > 0:
            p_pay = self.frame(q, payload_link, frames)[:3, 3]
            coms = np.vstack([coms, p_pay])
            masses = np.append(masses, payload_kg)
            owner = np.append(np.arange(self.n), self.tip(payload_link)[0])
        else:
            owner = np.arange(self.n)
        gvec = np.array([0.0, 0.0, -g])
        tau = np.zeros(self.n)
        for j in range(self.n):
            sel = owner >= j
            F = masses[sel, None] * gvec            # gravity force on each downstream mass
            r = coms[sel] - o[j]
            tau_g = float(np.sum(cross(r, F) @ a[j]))
            tau[j] = -tau_g                          # motor torque that cancels gravity
        return tau

    def gravity_torque_and_grad(self, q: Sequence[float], j: int, payload_kg: float = 0.0,
                                payload_link: str = "tcp_link", g: float = 9.81,
                                frames: Optional[List[np.ndarray]] = None) -> Tuple[float, np.ndarray]:
        """Holding torque of joint j and its analytic gradient d tau_j / d q (used by IK relief cost)."""
        frames = frames if frames is not None else self.joint_frames(q)
        o, a = self.joint_axes_world(frames)
        coms = np.array([frames[k][:3, :3] @ self.seg_com[k] + frames[k][:3, 3] for k in range(self.n)])
        masses = self.seg_mass
        owner = np.arange(self.n)
        if payload_kg > 0:
            coms = np.vstack([coms, self.frame(q, payload_link, frames)[:3, 3]])
            masses = np.append(masses, payload_kg)
            owner = np.append(owner, self.tip(payload_link)[0])
        sel = owner >= j
        C, M, OW = coms[sel], masses[sel] * g, owner[sel]
        # tau_hold_j = g * sum m * (a_j x r).z   (from (r x F).a = F.(a x r) with F = -m g z)
        aj = a[j]
        R = C - o[j]
        cz = aj[0] * R[:, 1] - aj[1] * R[:, 0]           # (a_j x r).z, vectorised
        tau = float(np.sum(M * cz))
        grad = np.zeros(self.n)
        for i in range(self.n):
            moved = OW >= i
            if not np.any(moved):
                continue
            if i >= j:
                dc = cross(a[i], C[moved] - o[i])                     # d c / d q_i
                grad[i] = float(np.sum(M[moved] * (aj[0] * dc[:, 1] - aj[1] * dc[:, 0])))
            else:
                v = cross(aj, R[moved])                               # rotate (a_j x r) about a_i
                w = cross(a[i], v)
                grad[i] = float(np.sum(M[moved] * w[:, 2]))
        return tau, grad
