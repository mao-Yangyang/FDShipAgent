import unittest

from fdsa.evaluation import aggregate, evaluate
from fdsa.policy import Policies
from fdsa.simulation import Simulation, load_scene


class EvaluationTests(unittest.TestCase):
    def test_swept_clearance_and_observed_contact(self):
        scene = load_scene()
        for y, violation, contact in [(4, False, False), (3, True, False), (2, True, True)]:
            with self.subTest(y=y):
                env = Simulation(scene, record=False)
                # Both endpoints are safe; the minimum occurs halfway through the step.
                before = {"A": {"position": [-10, y], "radius": 1}, "C": {"position": [0, 0], "radius": 1}}
                after = {"A": {"position": [10, y], "radius": 1}, "C": before["C"]}
                env.audit(before, after)
                r = env.summary()
                self.assertEqual(r["min_hull_gap_m"], y - 2)
                self.assertEqual(r["hull_clearance_violation"], violation)
                self.assertEqual(r["observed_ship_contact"], contact)

    def test_failure_and_timeout_stay_in_denominators(self):
        def row(success, violation, gap, seconds):
            return dict(completed=success, hull_clearance_violation=violation,
                        observed_ship_contact=gap <= 0, min_hull_gap_m=gap, c_voyage_time_s=seconds)

        rows = [row(True, False, 6, 101), row(True, False, 5, 99),
                row(False, True, 1, None), row(False, False, 4, 80)]
        stats = aggregate(rows)
        self.assertEqual(stats["mission_success_pct"], 50)
        self.assertEqual(stats["hull_clearance_violation_pct"], 25)
        self.assertEqual(stats["mean_min_hull_gap_m"], 4)
        self.assertEqual(stats["mean_successful_c_voyage_time_s"], 100)
        self.assertEqual(stats["observed_ship_contact_pct"], 0)
        self.assertIsNone(aggregate(rows[2:])["mean_successful_c_voyage_time_s"])

    def test_c_return_clock_and_fleet_clock(self):
        env = Simulation(load_scene(), record=False)
        self.assertIsNone(env.summary()["c_voyage_time_s"])
        env.c.transition("complete", 80)
        env.tick = round(150 / env.dt)
        summary = env.summary()
        self.assertEqual(summary["c_voyage_time_s"], 80)
        self.assertEqual(summary["time_s"], 150)
        self.assertFalse(summary["completed"])

    def test_each_mission_uses_the_same_seeds_without_training(self):
        scene = load_scene()
        scene["timeout_s"] = scene["integration_dt"]
        policy = Policies()
        result = evaluate(scene, policy, [scene["mission"][:1], scene["mission"][:2]], range(101, 103))
        self.assertEqual([v["seed"] for v in result["voyages"]], [101, 102, 101, 102])
        self.assertEqual(result["overall"]["voyages"], 4)
        self.assertTrue(all(v["timeout"] for v in result["voyages"]))
        self.assertIsNone(result["overall"]["mean_successful_c_voyage_time_s"])
        self.assertFalse(any(policy.updates.values()))
