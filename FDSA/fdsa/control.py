"""Deterministic course/speed and station-keeping control for planar vessels.

Coordinates are x-right, y-up, heading/yaw positive counter-clockwise. The
controller requests BODY forces, never assigns a vessel position or velocity.
"""
import math


def clamp(value, low, high):
    return max(low, min(high, value))


def angle_delta(target, current):
    return (target - current + math.pi) % math.tau - math.pi


class PlanarAutopilot:
    def __init__(self, settings, limits):
        self.settings, self.limits = settings, limits
        self.speed_integral = 0.0
        self.target_rate = 0.0
        self.last_command = {}

    def forces(self, vessel, command, dt):
        u, v, r = vessel.nu
        psi = vessel.heading
        co, si = math.cos(psi), math.sin(psi)
        current = vessel.current
        settings, limits = self.settings, self.limits
        hold = command.get("hold_position")
        if hold is not None:
            # DP is an explicit experimental capability with lateral thrust;
            # stopping propulsion alone cannot hold a vessel in a current.
            gain = settings["position_gain_s_inv"]
            vx, vy = [(hold[i] - vessel.position[i]) * gain for i in (0, 1)]
            norm = math.hypot(vx, vy)
            if norm > settings["hold_speed_mps"]:
                vx, vy = [q * settings["hold_speed_mps"] / norm for q in (vx, vy)]
            wx, wy = vx - current[0], vy - current[1]
            desired_u, desired_v = co * wx + si * wy, -si * wx + co * wy
            heading_error = angle_delta(command.get("hold_heading", psi), psi)
            desired_rate = settings["heading_gain_s_inv"] * heading_error
        else:
            speed = clamp(command["target_speed"], 0.0, limits["max_speed"])
            if "target_course" in command:
                course = command["target_course"]
                wx = speed * math.cos(course) - current[0]
                wy = speed * math.sin(course) - current[1]
                water_speed = math.hypot(wx, wy)
                # Known-current feed-forward; lateral drift is corrected by LOS
                # feedback rather than instantaneous sideslip cancellation.
                desired_heading = math.atan2(wy, wx) if water_speed > 0.01 else course
                desired_u = water_speed
            else:
                desired_heading, desired_u = command["target_heading"], speed
            desired_v = v  # underway: no commanded lateral force
            heading_error = angle_delta(desired_heading, psi)
            desired_rate = command.get("feedforward_yaw_rate", 0.0) + settings["heading_gain_s_inv"] * heading_error
            if "target_yaw_rate" in command:
                desired_rate = command["target_yaw_rate"]
            if not limits["can_turn_in_place"]:
                rate_bound = math.hypot(u,v) / limits["min_turn_radius"]
                desired_rate = clamp(desired_rate, -rate_bound, rate_bound)

        max_rate = math.radians(limits["max_yaw_rate_deg"])
        desired_rate = clamp(desired_rate, -max_rate, max_rate)
        rate_change = math.radians(limits.get("max_yaw_acceleration_deg", 8.0)) * dt
        self.target_rate += clamp(desired_rate - self.target_rate, -rate_change, rate_change)
        error_u = desired_u - u
        # Bounded integral; finite thrust and motor dynamics remain authoritative.
        self.speed_integral = clamp(self.speed_integral + error_u * dt, -0.5, 0.5)
        a_u = clamp(settings["speed_gain_s_inv"] * error_u + settings["speed_integral_gain"] * self.speed_integral,
                    -limits["deceleration"], limits["acceleration"])
        a_r = clamp(settings["yaw_gain_s_inv"] * (self.target_rate - r),
                    -math.radians(limits.get("max_yaw_acceleration_deg", 8.0)),
                    math.radians(limits.get("max_yaw_acceleration_deg", 8.0)))
        mx, my, iz = vessel.mass
        drag = vessel.drag(vessel.nu)
        # Computed-force feed-forward for the configured nominal plant.
        x_force = mx * a_u - my * v * r + drag[0]
        yaw_moment = iz * a_r + (my - mx) * u * v + drag[2]
        if hold is not None:
            a_v = clamp(settings["lateral_gain_s_inv"] * (desired_v - v),
                        -settings["lateral_acceleration_mps2"], settings["lateral_acceleration_mps2"])
            y_force = my * a_v + mx * u * r + drag[1]
        else:
            y_force = 0.0
        self.last_command = {"target_surge_mps": desired_u, "target_sway_mps": desired_v,
                             "target_yaw_rate": self.target_rate, "heading_error_rad": heading_error,
                             "station_keeping": hold is not None}
        return [x_force, y_force, yaw_moment]
