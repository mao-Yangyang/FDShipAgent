import copy
import json
import math
from pathlib import Path
import unittest
from fdsa.experiments import run_physical_checks, experiment_vessel
from fdsa.dynamics import PlanarVessel as VesselMotion
from fdsa.perception import public_state

ROOT = Path(__file__).resolve().parents[1]


class DynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = json.loads((ROOT/"configs/scene.json").read_text())
        cls.checks = run_physical_checks(cls.scene)

    def vessel(self):
        return experiment_vessel(self.scene)

    def test_unforced_water_relative_energy_dissipates(self):
        m = self.checks["cases"]["unforced_dissipation"]["metrics"]
        self.assertLessEqual(m["largest_energy_increase_j"],1e-8)
        self.assertLess(m["final_energy_j"],m["initial_energy_j"]*.01)

    def test_saturation_and_motor_lag_do_not_assign_velocity(self):
        m = VesselMotion(self.vessel())
        m.step_actuators([1e8,1e8,1e8],.1)
        self.assertGreater(m.speed,0)
        self.assertLess(m.speed,.1)
        self.assertGreater(abs(m.yaw_rate),0)
        for thrust in m.thrust:
            self.assertLess(abs(thrust),m.parameters["actuator"]["max_thrust_n"])
        self.assertLess(abs(m.azimuth[0]),math.radians(9)+1e-8)

    def test_zero_throttle_does_not_freeze_a_moving_vessel(self):
        v = self.vessel();v["initial_speed"]=1.5
        m = VesselMotion(v)
        m.step_actuators([0,0,0],.1)
        self.assertGreater(m.position[0],0)
        self.assertGreater(m.speed,1.0)
        self.assertLess(m.speed,1.5)

    def test_coriolis_creates_sway_during_turn(self):
        v = self.vessel();v["initial_speed"]=1.5
        m = VesselMotion(v)
        for _ in range(100):m.step_actuators([300,0,350],.1)
        self.assertGreater(m.yaw_rate,0)
        self.assertLess(m.nu[1],-.01)

    def test_velocity_observation_is_ground_velocity_not_heading_times_speed(self):
        v = self.vessel();v["initial_speed"]=1.5
        m = VesselMotion(v,{"current_velocity_mps":[0,.2]})
        m.nu=[1.5,.1,.02];m._update_velocity()
        s = public_state(m,v["radius"],0)
        self.assertAlmostEqual(s["velocity"][1],.3)
        self.assertAlmostEqual(math.hypot(*s["velocity"]),s["speed"])
        self.assertNotAlmostEqual(s["velocity"][1],s["speed"]*math.sin(s["heading"]))

    def test_uniform_current_advects_a_water_resting_vessel(self):
        m = VesselMotion(self.vessel(),{"current_velocity_mps":[.2,.1]})
        m.nu=[0,0,0];m._update_velocity()
        for _ in range(100):m.step_actuators([0,0,0],.1)
        self.assertAlmostEqual(m.position[0],2,places=8)
        self.assertAlmostEqual(m.position[1],1,places=8)

    def test_turn_circle_has_nonzero_radius_and_stable_rate(self):
        m = self.checks["cases"]["steady_turn"]["metrics"]
        self.assertGreater(m["radius_m"],20)
        self.assertLess(m["radius_m"],30)
        self.assertLess(m["radial_rmse_m"],.5)
        self.assertAlmostEqual(m["mean_yaw_rate_rad_s"],.06,places=3)

    def test_zigzag_has_inertia_and_reverses(self):
        m = self.checks["cases"]["zigzag"]["metrics"]
        self.assertGreater(m["reversals"],5)
        self.assertGreater(m["largest_heading_deg"],10.1)
        self.assertLess(m["largest_heading_deg"],25)

    def test_closed_loop_acceleration_and_finite_braking_distance(self):
        m = self.checks["cases"]["acceleration_braking"]["metrics"]
        self.assertLess(m["first_step_speed_mps"],.01)
        self.assertAlmostEqual(m["speed_at_40s_mps"],1.5,delta=.05)
        self.assertGreater(m["stopping_distance_m"],1)
        self.assertLess(m["final_speed_mps"],.02)

    def test_cross_current_tracking_recovers_after_detour(self):
        m = self.checks["cases"]["cross_current_reentry"]["metrics"]
        self.assertGreater(m["maximum_cross_track_m"],2)
        self.assertLess(m["tail_cross_track_rmse_m"],.2)
        self.assertLess(m["tail_mean_heading_deg"],-2)

    def test_station_keeping_uses_thrust_to_balance_current(self):
        m = self.checks["cases"]["station_keeping"]["metrics"]
        self.assertLess(m["final_position_error_m"],.2)
        self.assertLess(m["final_speed_mps"],.02)
        self.assertGreater(sum(abs(x) for x in m["final_thrust_n"]),10)

    def test_halving_time_step_converges(self):
        end = []
        for dt in (.1,.05):
            m=VesselMotion(self.vessel())
            for i in range(round(40/dt)):
                m.step({"target_speed":1.5,"target_heading":0,"target_yaw_rate":.04 if i*dt>10 else 0},dt)
            end.append(m)
        self.assertLess(math.dist(end[0].position,end[1].position),.3)
        self.assertLess(abs(end[0].heading-end[1].heading),.02)

    def test_invalid_parameters_and_nan_commands_rejected(self):
        for value in (0,-1,float("nan")):
            v=self.vessel();v["hydrodynamics"]["mass_kg"]=value
            with self.assertRaises(ValueError):VesselMotion(v)
        v=self.vessel();v["radius"]=1
        with self.assertRaises(ValueError):VesselMotion(v)
        for command in ({"target_speed":float("nan"),"target_heading":0},
                        {"target_speed":1,"target_heading":float("inf")},
                        {"hold_position":None,"target_speed":0,"target_heading":0},
                        {"hold_position":[0,float("nan")],"target_speed":0,"target_heading":0}):
            with self.assertRaises(ValueError):VesselMotion(self.vessel()).step(command,.1)
        for dt in (None,True,float("nan"),.5):
            with self.assertRaises(ValueError):VesselMotion(self.vessel()).step_actuators([0,0,0],dt)
        with self.assertRaises(ValueError):VesselMotion(self.vessel()).step_actuators([0,float("nan"),0],.1)
