import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from fdsa.language import Judge, parse_mission
from fdsa.perception import observe, contact_geometry
from fdsa.policy import Policies
from fdsa.simulation import Simulation, ROOT, load_scene, validate_mission
from fdsa.training import counterfactual, rollout


class Stub:
    def __init__(self, output):
        self.output, self.calls = output, []

    def tool_call(self, name, fields, instruction, context):
        self.calls.append(context)
        return self.output, {}


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        self.s = load_scene()
        self.env = Simulation(self.s, self.s["mission"][:1], record=False)

    def test_local_observation_boundary_and_hidden_world(self):
        env = self.env
        states = env.states()
        p = states["C"]["position"]
        states["A"]["position"] = [p[0]+50,p[1]]
        view = observe("C",states,env.chart,env.facilities)
        self.assertIn("A",view["contacts"])
        self.assertFalse(view["facilities"])
        states["A"]["position"][0] += .001
        v1 = observe("C",states,env.chart,env.facilities)
        self.assertFalse(v1["contacts"])
        states["A"]["position"] = [-1000,-900]
        v2 = observe("C",states,env.chart,env.facilities)
        self.assertEqual(v1,v2)
        self.assertEqual(env.c.prepare(v1,0),env.c.prepare(v2,0))
        self.assertNotIn("survey_segments",env.c.__dict__)

    def test_prolonged_voluntary_wait_reviewed_at_admissible_gate(self):
        env = self.env
        m = env.motions["C"]
        m.position = env.c.gate()
        m.heading = math.pi/2
        view = env.views(env.states())["C"]
        self.assertIn("wait",env.c.prepare(view,0)[2])
        env.c.command(view,"wait",0)
        self.assertNotIn("wait",env.c.prepare(view,25)[2])
        self.assertIn("request",env.c.prepare(view,25)[2])

    def test_handoff_requires_pose_and_local_facility(self):
        env = self.env
        with self.assertRaises(ValueError):
            env.step({"A":"measure","C":"request"})
        m = env.motions["C"]
        m.position = env.c.gate()
        m.heading = 0
        self.assertNotIn("request",env.decisions()["C"][2])
        m.heading = math.pi/2
        self.assertIn("request",env.decisions()["C"][2])
        env.step({"A":"measure","C":"request"})
        self.assertEqual(env.decisions()["C"][0],"berth")
        self.assertFalse(env.c.records)

    def test_repair_counts_only_previously_traversed_gap(self):
        from fdsa.agents import Survey
        a=Survey([{"id":"s","start":[0,0],"end":[20,0]}], self.s["survey_quality"])
        def state(x, speed):
            return {"position":[x,0],"speed":speed,"heading":0}
        a.after_step(state(0,1),state(5,1),5)
        a.after_step(state(5,.3),state(8,.3),10)
        a.begin_repair()
        a.after_step(state(8,1),state(2,1),6)
        a.phase="measure"
        a.after_step(state(2,1),state(12,1),10)
        self.assertAlmostEqual(a.repaired_m,3)
        self.assertAlmostEqual(a.reentry_m,6)

    def test_interrupted_service_and_abort_retry(self):
        c, f = self.env.c,self.env.facilities["T1"]
        c.facility = f
        c.transition("berth",60)
        own = {"position":f["landing"],"speed":.1,"heading":f["heading"]}
        c.after_step(own,61,.2)
        self.assertEqual(c.phase,"service")
        c.after_step(dict(own,speed=.8),62,.2)
        self.assertEqual((c.phase,c.service,len(c.records)),("abort",0,0))
        c.after_step(dict(own,position=c.gate()),80,.2)
        self.assertEqual(c.phase,"voyage")
        c.transition("berth",90)
        c.after_step(dict(own,position=c.gate()),191,.2)
        self.assertEqual(c.phase,"abort")

    def test_grade_filter_and_provenance(self):
        client = Stub({"preferred":"slow","citations":["r"],"support":["hull_gap"]})
        judge = Judge(client,lambda q:[{"id":"r","text":"规则","source":"lab","kind":"rule"}])
        context={"state":"near","view":self.env.views(self.env.states())["C"]}
        a={"action":"slow","completed":True,"failure":None,"timeout":False,"hull_gap_m":8,
           "foundation_gap_m":2,"c_safety_interventions":1,"survey_invalid_s":3,"repair_passes":0,"repaired_m":0,"reentry_m":0,
           "services":[],"c_remaining_distance_m":100,"voyage_end_s":300}
        b=dict(a,action="wait",failure="clearance",hull_gap_m=6)
        self.assertFalse(judge.compare(context,[a,b])["queried"])
        self.assertFalse(client.calls)
        b["failure"]=None
        self.assertEqual(judge.compare(context,[a,b])["preferred"],"slow")
        self.assertEqual(client.calls[-1]["evidence"][0]["source"],"lab")
        client.output["citations"]=["made-up"]
        self.assertEqual(judge.compare(context,[a,b])["preferred"],"abstain")
        client.output.update(citations=["r"], preferred="wait")
        self.assertEqual(judge.compare(context,[a,b])["preferred"],"abstain")

    def test_parsing_and_invalid_mission(self):
        stub=Stub({"stops":self.s["mission"][1:3]})
        self.assertEqual(parse_mission(stub,"T2、T3",self.env.chart,[]),self.s["mission"][1:3])
        for stops in ([],self.s["mission"]*2,[dict(self.s["mission"][0],window=[2,1])]):
            with self.assertRaises(ValueError):
                validate_mission(stops,self.env.chart)

    def test_side_sign(self):
        states=self.env.states()
        states["C"].update(position=[0,0],heading=math.pi/2)
        states["A"]["position"]=[12,5]
        view=observe("C",states,self.env.chart,self.env.facilities)
        self.assertEqual(contact_geometry(view)["A"]["side"],"starboard")

    def test_counterfactual_isolation(self):
        env=self.env
        env.scene=dict(env.scene,timeout_s=4)
        initial=copy.deepcopy(env.states())
        branch=counterfactual(env,Policies(),{"A":"measure","C":"advance"})
        self.assertTrue(branch["timeout"])
        self.assertEqual(env.states(),initial)
        self.assertEqual(env.time,0)

    def test_q_update_roundtrip(self):
        p=Policies()
        d=("voyage","near",("slow","wait"))
        p.update(d,"wait",1.5)
        self.assertEqual(p.choose(d),"wait")
        with tempfile.TemporaryDirectory() as path:
            file=Path(path)/"policy.json"
            p.save(file)
            self.assertEqual(Policies.load(file).choose(d),"wait")

    def test_trained_policy_full_voyages(self):
        policy=Policies.load(ROOT/"models/default.json")
        for n in (1,2,3):
            with self.subTest(n=n):
                env=Simulation(self.s,self.s["mission"][:n],record=False)
                result=rollout(env,policy)
                self.assertTrue(result["completed"],result)
                self.assertGreaterEqual(result["min_hull_gap_m"],2)
                self.assertGreaterEqual(result["min_foundation_gap_m"],0)
                self.assertTrue(result["survey"]["complete"])
                self.assertEqual([r["site"] for r in result["transport"]],[s["site"] for s in self.s["mission"][:n]])
                self.assertTrue(all(r["valid_s"]>=12-1e-8 for r in result["transport"]))
                self.assertLess(math.dist(env.c.home,env.motions["C"].position),1.5)
