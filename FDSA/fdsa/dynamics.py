"""Fossen-form 3-DOF dynamics with finite twin-azimuth actuator response.

Independent implementation of the standard planar equations documented at
https://www.fossen.biz/html/marineCraftModel.html . PVS/otter.py informs the
separation of propulsion, control and hydrodynamics; its ship parameters and
code are NOT copied. These nominal experiment vessels are not calibrated models
of Iceni Legend or X18. See docs/DYNAMICS_3DOF.md for assumptions and provenance.
"""
import math
from .control import PlanarAutopilot, angle_delta, clamp


MODEL = "fossen_3dof"


def validate_hydrodynamics(vessel):
    h = vessel["hydrodynamics"]
    def finite_positive(value, name, zero=False):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or (value < 0 if zero else value <= 0)):
            raise ValueError("水动力参数 " + name + " 无效。")
    for key in ("length_m", "beam_m", "mass_kg", "yaw_inertia_kg_m2"):
        finite_positive(h[key], key)
    # Enclosing-circle collision proxy must contain the declared footprint.
    if vessel["radius"] + 1e-9 < math.hypot(h["length_m"], h["beam_m"]) / 2:
        raise ValueError("船舶安全圆半径不能小于声明船体矩形的外接圆半径。")
    for key in ("added_mass", "linear_damping", "quadratic_damping"):
        values = h[key]
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError("水动力参数 " + key + " 必须包含三个分量。")
        for value in values:
            finite_positive(value, key, key != "linear_damping")
    a = h["actuator"]
    if a["type"] != "twin_azimuth":
        raise ValueError("当前三自由度执行器仅支持实验 twin_azimuth 配置。")
    for key in ("arm_m", "max_thrust_n", "thrust_coefficient", "motor_time_constant_s",
                "azimuth_time_constant_s", "azimuth_rate_deg_s", "max_shaft_acceleration_rad_s2"):
        finite_positive(a[key], key)
    for key in ("speed_gain_s_inv", "speed_integral_gain", "heading_gain_s_inv", "yaw_gain_s_inv",
                "position_gain_s_inv", "hold_speed_mps", "lateral_gain_s_inv", "lateral_acceleration_mps2"):
        finite_positive(h["controller"][key], key, key == "speed_integral_gain")


class PlanarVessel:
    model_name = MODEL

    def __init__(self, vessel, environment=None):
        validate_hydrodynamics(vessel)
        self.limits = vessel["dynamics"]
        self.parameters = vessel["hydrodynamics"]
        self.position = list(vessel["start"])
        self.heading = math.radians(vessel["heading_deg"])
        environment = environment or {}
        self.current = list(environment.get("current_velocity_mps", [0.0, 0.0]))
        # Initial speed is SOG along initial heading, preserving scenario semantics.
        speed = vessel.get("initial_speed", 0.0)
        co, si = math.cos(self.heading), math.sin(self.heading)
        self.nu = [speed - co * self.current[0] - si * self.current[1],
                   si * self.current[0] - co * self.current[1], 0.0]
        self.mass = [self.parameters["mass_kg"] + self.parameters["added_mass"][i] for i in (0, 1)]
        self.mass.append(self.parameters["yaw_inertia_kg_m2"] + self.parameters["added_mass"][2])
        self.controller = PlanarAutopilot(self.parameters["controller"], self.limits)
        self.shaft = [0.0, 0.0]
        self.azimuth = [0.0, 0.0]
        self.applied_force = [0.0, 0.0, 0.0]
        self.requested_force = [0.0, 0.0, 0.0]
        self.thrust = [0.0, 0.0]
        self.travelled, self.energy_used = 0.0, 0.0
        self.mechanical_work_j = 0.0
        self.max_ground_speed = speed
        self._update_velocity()

    @property
    def yaw_rate(self):
        return self.nu[2]

    def _update_velocity(self):
        co, si = math.cos(self.heading), math.sin(self.heading)
        u, v, _ = self.nu
        self.velocity = [co * u - si * v + self.current[0], si * u + co * v + self.current[1]]
        self.speed = math.hypot(*self.velocity)

    def drag(self, nu):
        return [(linear + quadratic * abs(value)) * value for linear, quadratic, value in
                zip(self.parameters["linear_damping"], self.parameters["quadratic_damping"], nu)]

    def kinetic_energy(self):
        """Energy relative to uniform water; useful for unforced passivity checks."""
        return sum(m * v * v / 2 for m, v in zip(self.mass, self.nu))

    def snapshot(self):
        return {"position": list(self.position), "heading": self.heading, "speed": self.speed,
                "yaw_rate": self.yaw_rate, "travelled": self.travelled, "energy_used": self.energy_used,
                "velocity": list(self.velocity), "surge_mps": self.nu[0], "sway_mps": self.nu[1],
                "water_speed_mps": math.hypot(*self.nu[:2]),
                "course_rad": math.atan2(self.velocity[1], self.velocity[0]) if self.speed > 1e-9 else self.heading,
                "model": self.model_name, "current_velocity_mps": list(self.current),
                "requested_force": list(self.requested_force), "applied_force": list(self.applied_force),
                "shaft_speed_rad_s": list(self.shaft), "azimuth_rad": list(self.azimuth),
                "thrust_n": list(self.thrust), "mechanical_work_j": self.mechanical_work_j,
                "control": dict(self.controller.last_command)}

    def _actuate(self, desired, dt):
        a = self.parameters["actuator"]
        x, y, moment = desired
        arm = a["arm_m"]
        # Two idealized pods on the transverse line through the CG, y=+/-arm.
        vectors = [(x / 2 - moment / (2 * arm), y / 2),
                   (x / 2 + moment / (2 * arm), y / 2)]
        actual_vectors = []
        for i, (fx, fy) in enumerate(vectors):
            force = min(a["max_thrust_n"], math.hypot(fx, fy))
            angle = math.atan2(fy, fx) if force > 1e-9 else self.azimuth[i]
            # Reversible propulsion avoids turning the pod 180 deg to brake.
            if abs(angle_delta(angle, self.azimuth[i])) > math.pi / 2:
                angle += math.pi
                force = -force
            angular_step = angle_delta(angle, self.azimuth[i]) * (1 - math.exp(-dt / a["azimuth_time_constant_s"]))
            bound = math.radians(a["azimuth_rate_deg_s"]) * dt
            self.azimuth[i] += clamp(angular_step, -bound, bound)
            target_shaft = math.copysign(math.sqrt(abs(force) / a["thrust_coefficient"]), force)
            shaft_step = (target_shaft - self.shaft[i]) * (1 - math.exp(-dt / a["motor_time_constant_s"]))
            bound = a["max_shaft_acceleration_rad_s2"] * dt
            self.shaft[i] += clamp(shaft_step, -bound, bound)
            self.thrust[i] = a["thrust_coefficient"] * self.shaft[i] * abs(self.shaft[i])
            actual_vectors.append([self.thrust[i] * math.cos(self.azimuth[i]),
                                   self.thrust[i] * math.sin(self.azimuth[i])])
        self.applied_force = [sum(f[i] for f in actual_vectors) for i in (0, 1)]
        self.applied_force.append(arm * (actual_vectors[1][0] - actual_vectors[0][0]))

    def _derivative(self, state):
        _, _, psi, u, v, r = state
        mx, my, iz = self.mass
        x, y, moment = self.applied_force
        drag = self.drag([u, v, r])
        return [math.cos(psi) * u - math.sin(psi) * v + self.current[0],
                math.sin(psi) * u + math.cos(psi) * v + self.current[1], r,
                (x + my * v * r - drag[0]) / mx,
                (y - mx * u * r - drag[1]) / my,
                (moment + (mx - my) * u * v - drag[2]) / iz]

    def _integrate(self, dt):
        # RK4 integrates coupled velocities and position. No velocity/yaw clipping.
        state = self.position + [self.heading] + self.nu
        k1 = self._derivative(state)
        k2 = self._derivative([s + dt * k / 2 for s, k in zip(state, k1)])
        k3 = self._derivative([s + dt * k / 2 for s, k in zip(state, k2)])
        k4 = self._derivative([s + dt * k for s, k in zip(state, k3)])
        updated = [s + dt * (a + 2*b + 2*c + d) / 6 for s, a, b, c, d in zip(state, k1, k2, k3, k4)]
        if not all(math.isfinite(x) for x in updated):
            raise ValueError("三自由度动力学积分失稳；请检查步长和船型参数。")
        previous = list(self.position)
        self.position, self.heading, self.nu = updated[:2], angle_delta(updated[2], 0.0), updated[3:]
        self._update_velocity()
        ds = math.hypot(*(self.position[i] - previous[i] for i in (0, 1)))
        self.travelled += ds
        self.max_ground_speed = max(self.max_ground_speed, self.speed)
        self.energy_used += dt * self.limits["hotel_energy_per_s"] + ds * self.limits["motion_energy_per_m"]
        # Positive generalized work proxy, not calibrated electrical consumption.
        self.mechanical_work_j += dt * max(0.0, sum(f*v for f, v in zip(self.applied_force, self.nu)))

    def step(self, command, dt):
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or not 0 < dt <= 0.2:
            raise ValueError("三自由度积分步必须在 (0, 0.2] 秒以内。")
        for key in ("target_speed", "target_heading", "target_course", "target_yaw_rate", "feedforward_yaw_rate", "hold_heading"):
            if key in command and (isinstance(command[key],bool) or not isinstance(command[key],(int,float)) or not math.isfinite(command[key])):
                raise ValueError("控制目标必须是有限数值。")
        if "hold_position" in command:
            hold = command["hold_position"]
            if not isinstance(hold, (list, tuple)) or len(hold) != 2 or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in hold):
                raise ValueError("驻留目标必须包含两个有限坐标。")
        self.requested_force = self.controller.forces(self, command, dt)
        self._actuate(self.requested_force, dt)
        self._integrate(dt)

    def step_actuators(self, force, dt):
        """Open-loop physical experiment: body force requests, before actuators."""
        if (not isinstance(force, (list, tuple)) or len(force) != 3 or
                not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in force) or
                isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or not 0 < dt <= 0.2):
            raise ValueError("开环实验输入或积分步无效。")
        self.requested_force = list(force)
        self._actuate(force, dt)
        self._integrate(dt)
