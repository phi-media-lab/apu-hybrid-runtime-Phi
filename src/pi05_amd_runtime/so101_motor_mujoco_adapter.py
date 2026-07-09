#!/usr/bin/env python3
"""Explicit SO101 motor-space <-> MuJoCo joint-space adapter.

The Pi0.5/SO101 checkpoint emits and consumes SO101 motor-space `.pos` values.
The current LeRobot Notes MuJoCo scene consumes radian-like position actuator
targets. This module keeps that conversion explicit and auditable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

ACTION_FEATURE_NAMES = tuple(f"{name}.pos" for name in JOINT_NAMES)

# Extracted in G74 from the SO101 Pi0.5 checkpoint processor stats.
STATE_MOTOR_Q01_Q99 = {
    "shoulder_pan": (-85.0629, 23.0744),
    "shoulder_lift": (-103.626, 33.133),
    "elbow_flex": (-4.68421, 96.019),
    "wrist_flex": (5.96472, 84.0223),
    "wrist_roll": (-29.4878, -2.66902),
    "gripper": (3.17802, 34.6887),
}

ACTION_MOTOR_Q01_Q99 = {
    "shoulder_pan": (-85.55290985107422, 23.77680778503418),
    "shoulder_lift": (-104.37188720703125, 33.07743453979492),
    "elbow_flex": (-7.197607040405273, 96.63016510009766),
    "wrist_flex": (5.198128700256348, 85.33271789550781),
    "wrist_roll": (-30.04146957397461, -2.3325769901275635),
    "gripper": (2.408787965774536, 35.13518142700195),
}

ACTION_MOTOR_MIN_MAX = {
    "shoulder_pan": (-95.78022003173828, 75.38461303710938),
    "shoulder_lift": (-105.62637329101562, 83.03296661376953),
    "elbow_flex": (-96.70330047607422, 97.23076629638672),
    "wrist_flex": (-35.120880126953125, 114.76923370361328),
    "wrist_roll": (-119.16483306884766, 48.57143020629883),
    "gripper": (0.0, 81.50074005126953),
}

ACTION_MOTOR_OBSERVED_CENTER_SCALE_P10_G80 = {
    "shoulder_pan": (-96.39439401626588, 34.61829195022584),
    "shoulder_lift": (-104.37188720703125, 33.07743453979492),
    "elbow_flex": (-24.220952892303472, 113.65351095199586),
    "wrist_flex": (-20.041449117660534, 110.5722957134247),
    "wrist_roll": (-50.765709292888644, 18.39166272878647),
    "gripper": (-2.243228018283844, 39.78719741106033),
}

ACTION_RANGE_PRESETS = {
    "q01_q99": ACTION_MOTOR_Q01_Q99,
    "stats_min_max": ACTION_MOTOR_MIN_MAX,
    "observed_center_scale_p10_g80": ACTION_MOTOR_OBSERVED_CENTER_SCALE_P10_G80,
}

# Extracted from external/lerobot_notes_so101_sim/mjcf/so101_new_calib.xml.
MUJOCO_CTRLRANGE = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
    "gripper": (-0.17453, 1.74533),
}


def _as_joint_dict(values: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
    if isinstance(values, Mapping):
        out: dict[str, float] = {}
        missing: list[str] = []
        for joint in JOINT_NAMES:
            if joint in values:
                out[joint] = float(values[joint])
            elif f"{joint}.pos" in values:
                out[joint] = float(values[f"{joint}.pos"])
            else:
                missing.append(joint)
        if missing:
            raise ValueError(f"missing SO101 joints: {missing}")
        return out

    if len(values) != len(JOINT_NAMES):
        raise ValueError(f"expected {len(JOINT_NAMES)} values, got {len(values)}")
    return {joint: float(value) for joint, value in zip(JOINT_NAMES, values, strict=True)}


def action_motor_range_preset(name: str) -> dict[str, tuple[float, float]]:
    if name not in ACTION_RANGE_PRESETS:
        raise ValueError(f"unknown action range preset {name!r}; choices: {sorted(ACTION_RANGE_PRESETS)}")
    return {joint: tuple(ACTION_RANGE_PRESETS[name][joint]) for joint in JOINT_NAMES}


def _linear_map(value: float, src: tuple[float, float], dst: tuple[float, float]) -> float:
    src_low, src_high = src
    dst_low, dst_high = dst
    if src_high == src_low:
        raise ValueError(f"zero-width source range: {src}")
    alpha = (value - src_low) / (src_high - src_low)
    return dst_low + alpha * (dst_high - dst_low)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _changed(before: float, after: float) -> bool:
    return not bool(np.isclose(before, after, rtol=1e-9, atol=1e-9))


@dataclass(frozen=True)
class AdapterConversion:
    input: dict[str, float]
    output: dict[str, float]
    clipped_input: dict[str, float]
    output_clamped: dict[str, float]
    input_outside_range: dict[str, bool]
    output_saturated: dict[str, bool]

    @property
    def input_outside_count(self) -> int:
        return int(sum(self.input_outside_range.values()))

    @property
    def output_saturation_count(self) -> int:
        return int(sum(self.output_saturated.values()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "output": self.output,
            "clipped_input": self.clipped_input,
            "output_clamped": self.output_clamped,
            "input_outside_range": self.input_outside_range,
            "output_saturated": self.output_saturated,
            "input_outside_count": self.input_outside_count,
            "output_saturation_count": self.output_saturation_count,
        }


class SO101MotorMuJoCoAdapter:
    """Linear quantile-range adapter for the current SO101 Pi0.5/MuJoCo route."""

    def __init__(
        self,
        state_motor_range: Mapping[str, tuple[float, float]] = STATE_MOTOR_Q01_Q99,
        action_motor_range: Mapping[str, tuple[float, float]] = ACTION_MOTOR_Q01_Q99,
        mujoco_ctrlrange: Mapping[str, tuple[float, float]] = MUJOCO_CTRLRANGE,
    ) -> None:
        self.state_motor_range = {joint: tuple(state_motor_range[joint]) for joint in JOINT_NAMES}
        self.action_motor_range = {joint: tuple(action_motor_range[joint]) for joint in JOINT_NAMES}
        self.mujoco_ctrlrange = {joint: tuple(mujoco_ctrlrange[joint]) for joint in JOINT_NAMES}

    def motor_action_to_mujoco(
        self,
        motor_action: Mapping[str, float] | Sequence[float],
        *,
        clamp_input: bool = True,
        clamp_output: bool = True,
    ) -> AdapterConversion:
        motor = _as_joint_dict(motor_action)
        clipped: dict[str, float] = {}
        mapped: dict[str, float] = {}
        clamped: dict[str, float] = {}
        input_outside: dict[str, bool] = {}
        output_saturated: dict[str, bool] = {}
        for joint in JOINT_NAMES:
            src = self.action_motor_range[joint]
            dst = self.mujoco_ctrlrange[joint]
            value = motor[joint]
            input_outside[joint] = bool(value < src[0] or value > src[1])
            clipped_value = _clamp(value, *src) if clamp_input else value
            mapped_value = _linear_map(clipped_value, src, dst)
            clamped_value = _clamp(mapped_value, *dst) if clamp_output else mapped_value
            clipped[joint] = float(clipped_value)
            mapped[joint] = float(mapped_value)
            clamped[joint] = float(clamped_value)
            output_saturated[joint] = _changed(mapped_value, clamped_value)
        return AdapterConversion(
            input=motor,
            output=mapped,
            clipped_input=clipped,
            output_clamped=clamped,
            input_outside_range=input_outside,
            output_saturated=output_saturated,
        )

    def mujoco_state_to_motor_state(
        self,
        mujoco_state: Mapping[str, float] | Sequence[float],
        *,
        clamp_input: bool = True,
    ) -> AdapterConversion:
        joint_state = _as_joint_dict(mujoco_state)
        clipped: dict[str, float] = {}
        mapped: dict[str, float] = {}
        output_clamped: dict[str, float] = {}
        input_outside: dict[str, bool] = {}
        output_saturated: dict[str, bool] = {}
        for joint in JOINT_NAMES:
            src = self.mujoco_ctrlrange[joint]
            dst = self.state_motor_range[joint]
            value = joint_state[joint]
            input_outside[joint] = bool(value < src[0] or value > src[1])
            clipped_value = _clamp(value, *src) if clamp_input else value
            mapped_value = _linear_map(clipped_value, src, dst)
            clipped[joint] = float(clipped_value)
            mapped[joint] = float(mapped_value)
            output_clamped[joint] = float(mapped_value)
            output_saturated[joint] = False
        return AdapterConversion(
            input=joint_state,
            output=mapped,
            clipped_input=clipped,
            output_clamped=output_clamped,
            input_outside_range=input_outside,
            output_saturated=output_saturated,
        )

    def motor_state_vector_from_mujoco(self, mujoco_state: Mapping[str, float] | Sequence[float]) -> np.ndarray:
        conversion = self.mujoco_state_to_motor_state(mujoco_state)
        return np.asarray([conversion.output[joint] for joint in JOINT_NAMES], dtype=np.float32)

    def mujoco_action_vector_from_motor(self, motor_action: Mapping[str, float] | Sequence[float]) -> np.ndarray:
        conversion = self.motor_action_to_mujoco(motor_action)
        return np.asarray([conversion.output_clamped[joint] for joint in JOINT_NAMES], dtype=np.float64)

    def contract(self) -> dict[str, Any]:
        return {
            "joint_names": list(JOINT_NAMES),
            "action_feature_names": list(ACTION_FEATURE_NAMES),
            "state_motor_q01_q99": self.state_motor_range,
            "action_motor_q01_q99": self.action_motor_range,
            "mujoco_ctrlrange": self.mujoco_ctrlrange,
            "mapping": "linear q01/q99 motor-space <-> MuJoCo actuator ctrlrange",
            "notes": [
                "This is an explicit simulation adapter, not a real SO101 calibration.",
                "Checkpoint state/action values are SO101 motor-space `.pos` values.",
                "MuJoCo targets are radian-like position actuator controls.",
            ],
        }


def run_self_test() -> dict[str, Any]:
    adapter = SO101MotorMuJoCoAdapter()
    action_low = [ACTION_MOTOR_Q01_Q99[joint][0] for joint in JOINT_NAMES]
    action_high = [ACTION_MOTOR_Q01_Q99[joint][1] for joint in JOINT_NAMES]
    state_low = [MUJOCO_CTRLRANGE[joint][0] for joint in JOINT_NAMES]
    state_high = [MUJOCO_CTRLRANGE[joint][1] for joint in JOINT_NAMES]
    action_low_conv = adapter.motor_action_to_mujoco(action_low)
    action_high_conv = adapter.motor_action_to_mujoco(action_high)
    state_low_conv = adapter.mujoco_state_to_motor_state(state_low)
    state_high_conv = adapter.mujoco_state_to_motor_state(state_high)
    checks = {
        "action_q01_maps_to_ctrl_low": all(
            np.isclose(action_low_conv.output_clamped[joint], MUJOCO_CTRLRANGE[joint][0])
            for joint in JOINT_NAMES
        ),
        "action_q99_maps_to_ctrl_high": all(
            np.isclose(action_high_conv.output_clamped[joint], MUJOCO_CTRLRANGE[joint][1])
            for joint in JOINT_NAMES
        ),
        "ctrl_low_maps_to_state_q01": all(
            np.isclose(state_low_conv.output[joint], STATE_MOTOR_Q01_Q99[joint][0])
            for joint in JOINT_NAMES
        ),
        "ctrl_high_maps_to_state_q99": all(
            np.isclose(state_high_conv.output[joint], STATE_MOTOR_Q01_Q99[joint][1])
            for joint in JOINT_NAMES
        ),
    }
    checks["overall_pass"] = all(checks.values())
    return {
        "contract": adapter.contract(),
        "examples": {
            "action_q01_to_mujoco": action_low_conv.as_dict(),
            "action_q99_to_mujoco": action_high_conv.as_dict(),
            "ctrl_low_to_motor_state": state_low_conv.as_dict(),
            "ctrl_high_to_motor_state": state_high_conv.as_dict(),
        },
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    result = run_self_test() if args.self_test else SO101MotorMuJoCoAdapter().contract()
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n")
    print(text)
    if args.self_test and not result["checks"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
