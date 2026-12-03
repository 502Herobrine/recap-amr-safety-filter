"""Seed-only physical scenarios and independent, epoch-indexed observation noise."""

import json
import math
from pathlib import Path

import numpy as np

from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle
from python_sim.core.sampled_separation import harmonic_absolute_maximum
from .runtime import BoundedNoise


ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = ROOT / "configs/stage_c_e1_protocol.json"


def startup_contract(protocol):
    """Analytic common first-hold witness under the declared rest/noise bounds."""
    source = json.loads((ROOT / protocol["base_configs"]["full"]).read_text())
    common = source["common"]
    length, half_width = common["shape"]["half_length"], common["shape"]["half_width"]
    radius = math.hypot(length, half_width)
    dt, rest = common["stopping"]["dt"], source["runtime"]["stop_tolerance"]
    slew = source["runtime"]["robust_control"]
    av, aw = slew["linear_slew_limit_mps2"], slew["angular_slew_limit_radps2"]
    dv, dw = common["drive"]["residual_v_bound"], common["drive"]["residual_omega_bound"]
    pose_p, pose_theta = source["observation"]["position_error_m"], source["observation"]["yaw_error_rad"]
    offset_theta = protocol["sampling"]["initial_pose_offset_high"][2]
    observed_angle = offset_theta + pose_theta
    interval_angle = observed_angle + pose_theta + rest*dt + .5*(aw+dw)*dt**2
    error = dv*harmonic_absolute_maximum(0., 1., -interval_angle, interval_angle)
    error += dw*harmonic_absolute_maximum(length, half_width, -interval_angle, interval_angle)
    V, W = rest + av*dt, rest + aw*dt
    jerk = math.hypot(V*W**2, 2*av*W+V*aw) + radius*math.hypot(3*aw*W, W**3)
    qh, qd = jerk+V*dw, jerk+(V+radius*W)*dw
    motion = rest*(1+radius)
    acceleration = -av*math.sin(observed_angle)-rest**2*(1+radius)
    chord = 2*math.sin(pose_theta/2)
    pose_h = 2*pose_p+2*radius*chord+V*pose_theta*dt
    pose_d = (2*(V+radius*W)+(dv+radius*dw)*dt)*chord
    d_end = -motion-error*dt-qd*dt**2/2-pose_d+acceleration*dt
    braking = common["braking"]
    scale = math.sqrt(2*braking["eta"]*braking["a_eff"])
    # Exact inverse of alpha(h)=scale*(sqrt(h+epsilon)-sqrt(epsilon)).
    h_end = (math.sqrt(braking["epsilon_h"])+max(0., -d_end)/scale)**2-braking["epsilon_h"]
    required_gap = common["geometry"]["wall_clearance"]+motion*dt+error*dt**2/2+qh*dt**3/6+pose_h-acceleration*dt**2/2+h_end
    support = length*math.sin(observed_angle)+half_width*math.cos(observed_angle)
    y_max = protocol["sampling"]["width_m"][0]/4-support-pose_p-required_gap
    return {"witness_net": [av, 0.], "rest_limit": rest, "observed_angle_bound_rad": observed_angle,
            "required_observed_wall_gap_m": required_gap,
            "derived_y_offset_max_m": y_max, "sampling_y_offset_m": math.floor(y_max/pose_p)*pose_p}


def accept_startup(states, config):
    """One common analytic rest/wall/input witness; no QP or seed filtering."""
    from .native_certificate_audit import NativeFullCertificateAudit
    from python_sim.core.sqrt_stopping_automaton import MotionMode
    contract = config["stage_c"]["start_contract"]
    audit = NativeFullCertificateAudit(config)
    result = []
    for robot, state in enumerate(states):
        support = audit.shape.half_length*abs(math.sin(state.theta)) + audit.shape.half_width*abs(math.cos(state.theta))
        gap = config["scenario"]["world"]["width"]/2-abs(state.y)-support
        rest = max(abs(state.v), abs(state.omega)) <= contract["rest_limit"]
        angle = abs(math.remainder(state.theta-robot*math.pi, 2*math.pi))
        angle_limit = contract["observed_angle_bound_rad"]
        net = audit._net_box(state, MotionMode.CRUISE, audit.drives[robot], [0., 0.])
        witness = np.array(contract["witness_net"])
        accepted = bool(rest and angle <= angle_limit and gap >= contract["required_observed_wall_gap_m"]
            and np.all(witness >= net.lower-1e-12) and np.all(witness <= net.upper+1e-12))
        result.append({"robot": robot, "accepted": accepted, "observed_wall_gap_m": gap, "rest": rest})
    if not all(row["accepted"] for row in result):
        raise ValueError("stage_c_start_contract_rejected:"+json.dumps(result))
    return result


def scene(seed, family, protocol):
    geometry_stream, observation_stream = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(geometry_stream)
    rule = protocol["sampling"]
    width = float(rng.uniform(*rule["width_m"]))
    lane = width / 4
    initial = np.array([[-rule["start_abs_x_m"], -lane, 0, 0, 0],
                        [rule["start_abs_x_m"], lane, math.pi, 0, 0]])
    low, high = list(rule["initial_pose_offset_low"]), list(rule["initial_pose_offset_high"])
    if family != "narrow":
        low[1], high[1] = rule["nearwall_initial_lateral_offset_m"]
    offsets = rng.uniform(low, high, (2, 3))
    initial[:, :3] += offsets
    goals_x = rng.uniform(*rule["goal_abs_x_m"], 2)
    return {"seed": seed, "family": "narrow" if family == "narrow" else "nearwall",
            "world": {"x_min": -4., "x_max": 4., "width": width},
            "initial_states": initial.tolist(),
            "goals": [[float(goals_x[0]), -float(lane), 0], [-float(goals_x[1]), float(lane), math.pi]],
            "initial_pose_offsets": offsets.tolist(),
            "observation_stream": {"entropy": seed, "spawn_key": list(observation_stream.spawn_key)}}


def scene_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def configuration(seed, family, method, protocol_path=PROTOCOL):
    protocol = json.loads(Path(protocol_path).read_text())
    if protocol["clock_mode"] != "lockstep" or protocol["controller_wall_timeout_s"] != 30:
        raise ValueError("Stage C uses the lockstep clock contract with a 30 s infrastructure timeout")
    config = json.loads((ROOT / protocol["base_configs"][method]).read_text())
    config["runtime"]["clock_mode"] = protocol["clock_mode"]
    config["runtime"]["robust_control"].update(speed_tube_v=protocol["speed_tube_v"], speed_tube_w=protocol["speed_tube_w"])
    sampled = scene(seed, family, protocol)
    config["scenario"].update({key: sampled[key] for key in ("world", "initial_states", "goals")})
    config["experiment"].update(seed=seed)
    config["observation"].update(seed=seed, start_after_s=protocol["profiles"][family]["start_after_s"])
    # The injected over-budget error is separate from the unchanged controller
    # coverage declaration. Both are saved in every runtime configuration.
    config["stage_c"] = {"protocol_path": str(Path(protocol_path).resolve()), "family": family,
                         "scene": sampled, "injection": protocol["profiles"][family], "start_contract": startup_contract(protocol)}
    contract = config["stage_c"]["start_contract"]
    if max(abs(v) for v in protocol["sampling"]["nearwall_initial_lateral_offset_m"]) > contract["sampling_y_offset_m"]:
        raise ValueError("Initial lateral sampling exceeds the analytic shared startup contract")
    return config


def validate_configuration(config):
    stage = config["stage_c"]
    expected = configuration(config["experiment"]["seed"], stage["family"],
                             config["diagnostic"]["method_alias"], stage["protocol_path"])
    if config != expected:
        raise ValueError("Stage C runtime must match its seed and predeclared protocol")
    if any(config["observation"].get(key, 0) != 0 for key in ("delay_s", "pose_delay_s")) or config["plant"]["execution_delay"] != 0:
        raise ValueError("Stage C refuses nonzero delay at startup")
    return config


class ProtocolNoise(BoundedNoise):
    def __init__(self, config):
        injection = config["stage_c"]["injection"]
        super().__init__(config["experiment"]["seed"], injection["position_error_m"],
                         injection["yaw_error_rad"], mode=self.INDEXED)
        self.direction = injection["direction"]
        self.signs = []
        for initial in config["scenario"]["initial_states"]:
            theta = initial[2]
            sign = max((-1, 1), key=lambda v: .5 * abs(math.sin(theta+v*self.yaw)) + .3 * abs(math.cos(theta+v*self.yaw)))
            self.signs.append((math.copysign(1., initial[1]), sign))

    def _generator(self, robot_id, source_epoch_ns):
        child = np.random.SeedSequence(self.seed).spawn(2)[1]
        stream = np.random.SeedSequence(child.entropy, spawn_key=(*child.spawn_key, robot_id, source_epoch_ns))
        return np.random.default_rng(stream)

    def apply(self, states, *, source_epoch_ns, robot_ids):
        if self.direction == "symmetric":
            return super().apply(states, source_epoch_ns=source_epoch_ns, robot_ids=robot_ids)
        result = []
        for state, robot in zip(states, robot_ids, strict=True):
            rng = self._generator(robot, source_epoch_ns)
            side, yaw_sign = self.signs[robot]
            y_error = side * rng.uniform(.5, 1.) * self.position
            theta = state.theta + yaw_sign * rng.uniform(.5, 1.) * self.yaw
            result.append(State(state.x, state.y + y_error, wrap_angle(theta), state.v, state.omega))
        return result
