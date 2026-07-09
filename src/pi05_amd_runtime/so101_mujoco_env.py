#!/usr/bin/env python3
"""Reusable headless SO101 MuJoCo environment for the LeRobot Notes scene."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


DEFAULT_SCENE = Path("external/lerobot_notes_so101_sim/mjcf/scene_jenga.xml")

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

CUBE_NAMES = ("cube_A", "cube_B", "cube_C")

AVAILABLE_CAMERAS = ("side", "top", "wrist")

HOME_TARGET = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -1.7,
    "elbow_flex": 1.55,
    "wrist_flex": 1.14,
    "wrist_roll": -1.5,
    "gripper": -0.1,
}

CUBE_RESET_RANGES = {
    "cube_A": {"x": (0.27, 0.30), "y": (-0.03, 0.03)},
    "cube_B": {"x": (0.25, 0.30), "y": (-0.16, -0.09)},
    "cube_C": {"x": (0.25, 0.30), "y": (0.09, 0.16)},
}

CUBE_RESET_Z = (0.09, 0.15)


def _name_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise KeyError(f"missing {obj_type.name}: {name}")
    return int(obj_id)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _uniform_quat_wxyz(rng: np.random.Generator) -> np.ndarray:
    quat = rng.normal(size=4)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    quat = quat / norm
    if quat[0] < 0.0:
        quat = -quat
    return quat.astype(np.float64)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


class SO101MuJoCoEnv:
    """Small programmatic wrapper around the page's SO101/Jenga MuJoCo scene."""

    def __init__(
        self,
        scene_path: str | Path = DEFAULT_SCENE,
        control_dt: float = 1.0 / 30.0,
        apply_wrist_roll_offset: bool = True,
    ) -> None:
        self.scene_path = Path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self.control_dt = float(control_dt)
        self.apply_wrist_roll_offset = bool(apply_wrist_roll_offset)
        self.joint_info = self._collect_joint_info()
        self.cube_info = self._collect_cube_info()
        self.last_external_action = dict(HOME_TARGET)
        self.last_ctrl = {name: 0.0 for name in JOINT_NAMES}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        mujoco.mj_forward(self.model, self.data)

    @property
    def sim_timestep(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def default_nsteps(self) -> int:
        return max(1, int(round(self.control_dt / self.sim_timestep)))

    def _collect_joint_info(self) -> dict[str, dict[str, Any]]:
        info: dict[str, dict[str, Any]] = {}
        for name in JOINT_NAMES:
            joint_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actuator_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            low, high = self.model.actuator_ctrlrange[actuator_id]
            info[name] = {
                "joint_id": joint_id,
                "actuator_id": actuator_id,
                "qposadr": int(self.model.jnt_qposadr[joint_id]),
                "qveladr": int(self.model.jnt_dofadr[joint_id]),
                "ctrlrange": [float(low), float(high)],
            }
        return info

    def _collect_cube_info(self) -> dict[str, dict[str, Any]]:
        info: dict[str, dict[str, Any]] = {}
        for name in CUBE_NAMES:
            body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            joint_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
            info[name] = {
                "body_id": body_id,
                "joint_id": joint_id,
                "qposadr": int(self.model.jnt_qposadr[joint_id]),
                "qveladr": int(self.model.jnt_dofadr[joint_id]),
            }
        return info

    def _action_to_dict(self, action: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
        if isinstance(action, Mapping):
            missing = [name for name in JOINT_NAMES if name not in action]
            if missing:
                raise ValueError(f"missing action keys: {missing}")
            return {name: float(action[name]) for name in JOINT_NAMES}

        if len(action) != len(JOINT_NAMES):
            raise ValueError(f"expected {len(JOINT_NAMES)} action values, got {len(action)}")
        return {name: float(value) for name, value in zip(JOINT_NAMES, action, strict=True)}

    def reset(
        self,
        seed: int | None = None,
        randomize_cubes: bool = True,
        settle_steps: int = 0,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.model.qpos0
        self.data.qvel[:] = 0.0
        self.data.act[:] = 0.0
        self.set_action(HOME_TARGET)

        if randomize_cubes:
            for name in CUBE_NAMES:
                cube = self.cube_info[name]
                qposadr = int(cube["qposadr"])
                qveladr = int(cube["qveladr"])
                ranges = CUBE_RESET_RANGES[name]
                x = rng.uniform(*ranges["x"])
                y = rng.uniform(*ranges["y"])
                z = rng.uniform(*CUBE_RESET_Z)
                quat = _uniform_quat_wxyz(rng)
                self.data.qpos[qposadr : qposadr + 7] = [x, y, z, *quat.tolist()]
                self.data.qvel[qveladr : qveladr + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)
        for _ in range(max(0, int(settle_steps))):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def set_action(self, action: Mapping[str, float] | Sequence[float]) -> dict[str, Any]:
        external = self._action_to_dict(action)
        ctrl: dict[str, float] = {}
        saturated: dict[str, bool] = {}
        for name in JOINT_NAMES:
            value = external[name]
            if self.apply_wrist_roll_offset and name == "wrist_roll":
                value -= math.pi / 2.0
            low, high = self.joint_info[name]["ctrlrange"]
            clamped = _clamp(value, low, high)
            actuator_id = int(self.joint_info[name]["actuator_id"])
            self.data.ctrl[actuator_id] = clamped
            ctrl[name] = float(clamped)
            saturated[name] = bool(clamped != value)
        self.last_external_action = external
        self.last_ctrl = ctrl
        return {
            "external_action": external,
            "ctrl": ctrl,
            "saturated": saturated,
            "saturation_count": int(sum(saturated.values())),
        }

    def step(
        self,
        action: Mapping[str, float] | Sequence[float],
        nsteps: int | None = None,
        control_dt: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        before_state = np.asarray(self.get_state(), dtype=np.float64)
        before_cubes = {name: self.get_cube_pose(name)["xyz"] for name in CUBE_NAMES}
        action_info = self.set_action(action)

        if nsteps is None:
            if control_dt is None:
                nsteps = self.default_nsteps
            else:
                nsteps = max(1, int(round(float(control_dt) / self.sim_timestep)))
        nsteps = int(nsteps)

        for _ in range(nsteps):
            mujoco.mj_step(self.model, self.data)

        obs = self.observe()
        after_state = np.asarray(obs["state"], dtype=np.float64)
        deltas = np.abs(after_state - before_state).tolist()
        cube_displacement = {}
        for name in CUBE_NAMES:
            before_xyz = np.asarray(before_cubes[name], dtype=np.float64)
            after_xyz = np.asarray(obs["cubes"][name]["xyz"], dtype=np.float64)
            cube_displacement[name] = float(np.linalg.norm(after_xyz - before_xyz))

        metrics = {
            "time": float(self.data.time),
            "nsteps": nsteps,
            "control_dt": float(nsteps * self.sim_timestep),
            "action": action_info,
            "joint_delta_abs": {
                "per_joint": {name: float(delta) for name, delta in zip(JOINT_NAMES, deltas, strict=True)},
                "p50": _percentile(deltas, 50),
                "p95": _percentile(deltas, 95),
                "max": float(max(deltas) if deltas else 0.0),
            },
            "cube_displacement": cube_displacement,
            "contacts": self.get_contacts(),
        }
        return obs, metrics

    def observe(self) -> dict[str, Any]:
        return {
            "time": float(self.data.time),
            "joint_names": list(JOINT_NAMES),
            "state": self.get_state(),
            "cubes": {name: self.get_cube_pose(name) for name in CUBE_NAMES},
            "contacts": self.get_contacts(),
        }

    def render(
        self,
        camera: str = "side",
        width: int = 224,
        height: int = 224,
    ) -> np.ndarray:
        key = (int(width), int(height))
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=key[1], width=key[0])
            self._renderers[key] = renderer
        renderer.update_scene(self.data, camera=self._camera(camera))
        return renderer.render().copy()

    def render_observation(
        self,
        cameras: Sequence[str] = ("side", "wrist"),
        width: int = 224,
        height: int = 224,
    ) -> dict[str, np.ndarray]:
        return {camera: self.render(camera=camera, width=width, height=height) for camera in cameras}

    def _camera(self, camera: str) -> mujoco.MjvCamera:
        if camera == "side":
            return self._side_camera()
        if camera == "top":
            return self._top_camera()
        if camera == "wrist":
            return self._wrist_site_camera()
        raise ValueError(f"unknown camera: {camera}")

    def _side_camera(self) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [0.25, 0.0, 0.06]
        camera.distance = 0.65
        camera.azimuth = -90.0
        camera.elevation = -30.0
        return camera

    def _top_camera(self) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [0.27, 0.0, 0.04]
        camera.distance = 0.72
        camera.azimuth = -90.0
        camera.elevation = -88.0
        return camera

    def _wrist_site_camera(self) -> mujoco.MjvCamera:
        wrist = np.asarray(self.get_site_pose("wrist_cam")["xpos"], dtype=np.float64)
        target = np.array([0.28, 0.0, 0.04], dtype=np.float64)
        diff = wrist - target
        distance = float(np.linalg.norm(diff))
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = target
        camera.distance = max(0.08, distance)
        camera.azimuth = math.degrees(math.atan2(float(diff[1]), float(diff[0])))
        camera.elevation = math.degrees(math.asin(float(diff[2]) / distance)) if distance > 0.0 else -30.0
        return camera

    def get_state(self) -> list[float]:
        return [float(self.data.qpos[int(self.joint_info[name]["qposadr"])]) for name in JOINT_NAMES]

    def get_cube_pose(self, name: str) -> dict[str, Any]:
        if name not in self.cube_info:
            raise KeyError(f"unknown cube: {name}")
        info = self.cube_info[name]
        body_id = int(info["body_id"])
        qposadr = int(info["qposadr"])
        qpos = [float(value) for value in self.data.qpos[qposadr : qposadr + 7]]
        xyz = [float(value) for value in self.data.xpos[body_id]]
        quat = [float(value) for value in qpos[3:7]]
        return {
            "xyz": xyz,
            "quat_wxyz": quat,
            "qpos": qpos,
            "body_id": body_id,
        }

    def get_body_pos(self, name: str) -> list[float]:
        body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return [float(value) for value in self.data.xpos[body_id]]

    def get_site_pose(self, name: str) -> dict[str, list[float]]:
        site_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return {
            "xpos": [float(value) for value in self.data.site_xpos[site_id]],
            "xmat": [float(value) for value in self.data.site_xmat[site_id]],
        }

    def get_contacts(self) -> dict[str, Any]:
        contacts = []
        cube_contact_counts = {name: 0 for name in CUBE_NAMES}
        for index in range(int(self.data.ncon)):
            contact = self.data.contact[index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            geom1_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or f"geom_{geom1}"
            geom2_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or f"geom_{geom2}"
            for cube in CUBE_NAMES:
                if geom1_name.startswith(cube) or geom2_name.startswith(cube):
                    cube_contact_counts[cube] += 1
            contacts.append(
                {
                    "geom1": geom1_name,
                    "geom2": geom2_name,
                    "dist": float(contact.dist),
                    "pos": [float(value) for value in contact.pos],
                }
            )
        return {
            "count": int(self.data.ncon),
            "cube_contact_counts": cube_contact_counts,
            "contacts": contacts,
        }

    def model_summary(self) -> dict[str, Any]:
        return {
            "scene": str(self.scene_path),
            "sim_timestep": self.sim_timestep,
            "control_dt": self.control_dt,
            "default_nsteps": self.default_nsteps,
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
            "nbody": int(self.model.nbody),
            "ngeom": int(self.model.ngeom),
            "nmesh": int(self.model.nmesh),
            "ncam": int(self.model.ncam),
            "nsite": int(self.model.nsite),
            "joint_names": list(JOINT_NAMES),
            "cube_names": list(CUBE_NAMES),
            "available_cameras": list(AVAILABLE_CAMERAS),
            "joint_info": self.joint_info,
            "apply_wrist_roll_offset": self.apply_wrist_roll_offset,
            "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
        }

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()


__all__ = [
    "AVAILABLE_CAMERAS",
    "CUBE_NAMES",
    "DEFAULT_SCENE",
    "HOME_TARGET",
    "JOINT_NAMES",
    "SO101MuJoCoEnv",
]
