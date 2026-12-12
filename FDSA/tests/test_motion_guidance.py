import copy
import math
import unittest

from fdsa.agents import brake
from fdsa.planning import TurnPath, point_segment_distance
from fdsa.safety import forecast
from fdsa.simulation import Simulation, load_scene


class MotionGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.env = Simulation(load_scene(), record=False)

    def test_forward_connector_reaches_pose_and_respects_chart(self):
        start, end = (0, 0), (80, 0)
        path = TurnPath.connect(start,-math.pi/2,end,math.pi/2,12,lambda a,b: True)
        self.assertAlmostEqual(math.dist(path.points[0],start),0)
        self.assertAlmostEqual(math.dist(path.points[-1],end),0)
        for a,b,h in [(path.points[0],path.points[1],-math.pi/2),
                      (path.points[-2],path.points[-1],math.pi/2)]:
            self.assertLess(abs(math.atan2(b[1]-a[1],b[0]-a[0])-h),.10)
        self.assertIsNone(TurnPath.connect(start,0,end,0,12,
                          lambda a,b: point_segment_distance(end,a,b)>1))

    def test_reentry_uses_forward_thrust_and_keeps_coverage_open(self):
        survey = self.env.a
        survey.index = 1
        survey.begin_repair(count=False)
        view = self.env.views(self.env.states())["A"]
        view["own"].update(position=[290.63,395],heading=-math.pi/2)
        command = survey.command(view,"recover")
        self.assertGreater(command["target_speed"],0)
        self.assertNotIn("hold_position",command)
        self.assertEqual(survey.ledger.snapshot()["covered_m"],0)

    def test_fast_transverse_arrival_keeps_underway_control(self):
        c = self.env.c
        site = self.env.facilities["T1"]
        own = {"position":[330,530],"heading":0,"velocity":[3.6,0],"speed":3.6,"radius":12}
        view = {"own":own,"facilities":{"T1":site},"contacts":{}}
        self.assertNotIn("request",c.prepare(view,0)[2])
        cmd = c.command(view,"advance",0)
        self.assertNotIn("hold_position",cmd)
        self.assertLess(cmd["target_speed"],3.6)

    def test_intermediate_waypoint_advances_between_policy_decisions(self):
        c = self.env.c
        c.index = len(c.stops)
        c.transition("return",0)
        c.path = [[250,200],c.home]
        own = {"position":[249,200],"heading":math.pi,"velocity":[-3.6,0],"speed":3.6}
        c.command({"own":own},"advance",.2)
        self.assertEqual(c.path,[c.home])

    def test_safety_forecast_preserves_live_actuators_and_controller(self):
        motion = self.env.motions["A"]
        view = self.env.views(self.env.states())["A"]
        view["contacts"]["C"] = dict(view["own"],position=[290.63,485],velocity=[0,0],radius=3)
        initial = copy.deepcopy(motion.snapshot())
        g,_ = forecast(view,brake(view["own"]),motion)
        self.assertLess(g,11)
        self.assertEqual(initial,motion.snapshot())
        self.assertEqual(motion.controller.speed_integral,0)
