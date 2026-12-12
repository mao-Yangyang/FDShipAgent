"""Synchronous physics and training environment. Ground truth remains on this side."""
import json
import math
import random
from pathlib import Path

from .agents import Survey, Transport, approach_speed, station, track
from .dynamics import PlanarVessel
from .perception import observe, public_state
from .safety import LocalShield
from .planning import Planner, point_segment_distance

ROOT = Path(__file__).resolve().parents[1]
MIN_HULL_CLEARANCE_M = 2.0


def load_scene(path=ROOT/"configs/scene.json"):
    return json.loads(Path(path).read_text())


def validate_mission(stops, chart):
    if not isinstance(stops, list) or not 1 <= len(stops) <= 3:
        raise ValueError("航次须包含 1 至 3 个站点")
    seen = set()
    for stop in stops:
        if not isinstance(stop, dict) or stop.get("site") not in chart or stop["site"] in seen:
            raise ValueError("风机编号无效或重复")
        seen.add(stop["site"])
        win = stop.get("window")
        def number(x):
            return type(x) in (float, int) and math.isfinite(x)
        if (not isinstance(win, list) or len(win) != 2 or not all(number(x) for x in win)
                or not 0 <= win[0] <= win[1] or not number(stop.get("service_s")) or stop["service_s"] <= 0):
            raise ValueError("无效的服务窗口或时长")
    return stops


class Simulation:
    def __init__(self, scene, stops=None, *, seed=None, record=True):
        self.scene = scene
        self.chart = {t["id"]:t["center"] for t in scene["turbines"]}
        stops = validate_mission(scene["mission"] if stops is None else stops, self.chart)
        cfg = scene["local_facility"]
        self.facilities = {}
        for site, center in self.chart.items():
            heading = math.radians(cfg["approach_heading_deg"])
            self.facilities[site] = dict(center=center, heading=heading, work_radius=cfg["work_radius"],
                foundation_radius=cfg["foundation_radius"], landing=[
                    center[0]-cfg["landing_offset_m"]*math.cos(heading), center[1]-cfg["landing_offset_m"]*math.sin(heading)])
        self.spec = {v["id"]:v for v in scene["vessels"]}
        self.dt = scene["integration_dt"]
        self.interval = round(scene["decision_dt"]/self.dt)
        if not 0 < self.dt <= .2 or self.interval < 1 or not math.isclose(self.interval*self.dt, scene["decision_dt"]):
            raise ValueError("决策周期必须为物理积分步长的整数倍")
        rng = random.Random(seed)
        self.motions = {}
        for sid, v in self.spec.items():
            if seed is not None and sid == "C":
                v = dict(v, start=[v["start"][0]+rng.uniform(-9,9), v["start"][1]+rng.uniform(-6,6)],
                         heading_deg=v["heading_deg"]+rng.uniform(-8,8))
            self.motions[sid] = PlanarVessel(v, scene["environment"])
        c_actuator = self.spec["C"]["hydrodynamics"]["actuator"]
        self.c = Transport(self.chart, self.motions["C"].position, stops, self.spec["C"]["dynamics"],
                           c_actuator["motor_time_constant_s"] + c_actuator["azimuth_time_constant_s"])
        a_limits = self.spec["A"]["dynamics"]
        turn_radius = max(a_limits["min_turn_radius"]*1.5, 1.5/math.radians(a_limits["max_yaw_rate_deg"]))
        self.shields = {sid:LocalShield() for sid in self.spec}
        self.a = Survey([seg for seg in scene["survey_segments"] if seg["owner"] == "A"], scene["survey_quality"],
                        radius=turn_radius, chart=self.chart)
        self.routes = {sid:Planner(self.chart).route(v["start"], v["goal"])[1:]
                       for sid, v in self.spec.items() if sid in ("B","D")}
        self.finished = set()
        self.tick = 0
        self.failure = None
        self.min_gap = self.min_foundation = math.inf
        self.record = record
        self.frames = []
        self.action_log = []
        self.interventions = dict.fromkeys(self.spec, 0)
        self.sample()

    @property
    def time(self):
        return round(self.tick*self.dt, 8)

    @property
    def done(self):
        return bool(self.failure or self.time >= self.scene["timeout_s"] or
                    (self.c.phase == self.a.phase == "complete" and self.finished == self.routes.keys()))

    def states(self):
        return {sid:public_state(m, self.spec[sid]["radius"], self.time) for sid,m in self.motions.items()}

    def views(self, states):
        return {sid:observe(sid, states, self.chart, self.facilities) for sid in self.spec}

    def decisions(self):
        views = self.views(self.states())
        result = {}
        if self.c.phase != "complete":
            result["C"] = self.c.prepare(views["C"], self.time)
        if self.a.phase != "complete":
            result["A"] = self.a.prepare(views["A"])
        return result

    def background(self, sid, view):
        own, spec = view["own"], self.spec[sid]
        if self.time < spec.get("leave_s", 0):
            return station(own, spec["start"], math.radians(spec["heading_deg"]))
        path = self.routes[sid]
        if len(path)>1 and math.dist(own["position"], path[0])<3:
            path.pop(0)
        d = math.dist(own["position"], path[0])
        if d<1 and own["speed"]<.25 and len(path)==1:
            self.finished.add(sid)
        if sid in self.finished:
            return station(own, path[0], own["heading"])
        speed = 2.4 if sid=="B" else 1.4
        if len(path)==1:
            speed = min(speed, approach_speed(d-.2,spec["dynamics"]["deceleration"]*.6,2), .12+.2*d)
        return track(own,path[0],speed)

    def sample(self):
        if self.record:
            self.frames.append({"t":self.time,"p":{k:[round(v.position[0],2),round(v.position[1],2),
                                round(v.heading,3)] for k,v in self.motions.items()},
                                "c":self.c.phase,"a":self.a.phase,"i":self.c.index})

    def step(self, actions):
        """Hold a skill action for one decision interval; recheck sensors every physics step."""
        allowed = self.decisions()
        if actions.keys() != allowed.keys() or any(action not in allowed[sid][2] for sid, action in actions.items()):
            raise ValueError("动作与当前技能或本船交接条件不匹配")
        if self.record:
            contacts = self.views(self.states())
            self.action_log.append({"t":self.time,"decisions":{
                sid:{"skill":allowed[sid][0],"state":allowed[sid][1],"action":action,
                     "visible":list(contacts[sid]["contacts"])} for sid,action in actions.items()}})
        target = self.c.target()
        initial_d = math.dist(self.motions["C"].position, target)
        service = self.c.service
        idx = len(self.c.records)
        initial_phase = self.c.phase
        repairs = self.a.repairs
        covered = self.a.ledger.snapshot()["covered_m"]
        start = self.time
        overrides = dict(self.interventions)
        for _ in range(self.interval):
            if self.done:
                break
            before = self.states()
            views = self.views(before)
            cmds = {}
            for sid, view in views.items():
                if sid == "C":
                    # A handover request is effective once, under the same snapshot as admission.
                    action = actions.get(sid, "advance")
                    if self.c.phase != initial_phase:
                        action = "stabilize" if self.c.phase in ("berth","service") else "advance"
                    cmd = self.c.command(view, action, self.time)
                elif sid == "A":
                    cmd = self.a.command(view, actions.get(sid, "measure"))
                else:
                    cmd = self.background(sid, view)
                safe = self.shields[sid].command(view, cmd, self.motions[sid], self.time)
                if safe != cmd:
                    self.interventions[sid] += 1
                    if sid == "C" and self.c.phase in ("berth","service"):
                        self.c.abort(self.time)
                cmds[sid] = safe
            for sid, cmd in cmds.items():
                self.motions[sid].step(cmd, self.dt)
            self.tick += 1
            after = self.states()
            self.c.after_step(after["C"], self.time, self.dt)
            self.a.after_step(before["A"], after["A"], self.dt)
            self.audit(before, after)
            if self.record:
                self.sample()
            if self.c.phase != initial_phase:
                break
        progress = initial_d-math.dist(self.motions["C"].position, target)
        dt = self.time-start
        reward_c = .25*progress - .035*dt + .4*max(0,self.c.service-service) + 10*(len(self.c.records)-idx)
        if self.c.phase != initial_phase:
            reward_c += -4 if self.c.phase=="abort" else 2
        if len(self.c.records) > idx:
            reward_c -= .06 * self.c.records[-1]["late_s"]
        reward_c -= .6 * (self.a.repairs-repairs)
        gain = self.a.ledger.snapshot()["covered_m"]-covered
        reward_a = .5*gain - .04*dt
        rewards = {"A":reward_a, "C":reward_c}
        for sid in rewards:
            rewards[sid] -= .03*(self.interventions[sid]-overrides[sid])
            if self.failure or (self.done and self.time>=self.scene["timeout_s"]):
                rewards[sid] -= 50
        return rewards

    def audit(self, before, after):
        for sid, own in after.items():
            p, q = before[sid]["position"], own["position"]
            for f in self.facilities.values():
                gap = point_segment_distance(f["center"], p, q)-own["radius"]-f["foundation_radius"]
                self.min_foundation = min(self.min_foundation, gap)
                if gap < 0:
                    self.failure = f"{sid} 侵入风机基础"
            for tid in after:
                if tid >= sid:
                    continue
                rel0 = [a-b for a,b in zip(p,before[tid]["position"])]
                rel1 = [a-b for a,b in zip(q,after[tid]["position"])]
                gap = point_segment_distance((0,0),rel0,rel1)-own["radius"]-after[tid]["radius"]
                self.min_gap = min(self.min_gap, gap)
                if gap < MIN_HULL_CLEARANCE_M:
                    self.failure = f"{sid}/{tid} 船体包络间距小于 {MIN_HULL_CLEARANCE_M:g} m"

    def summary(self):
        ledger = self.a.ledger.snapshot()
        completed = (not self.failure and self.c.phase == self.a.phase == "complete"
                     and self.finished == self.routes.keys())
        c_return = next((event["t"] for event in self.c.events if event["to"] == "complete"), None)
        return {"completed":completed, "failure":self.failure,
                "timeout":not completed and not self.failure and self.time>=self.scene["timeout_s"], "time_s":self.time,
                "c_voyage_time_s":c_return,
                "hull_clearance_violation":self.min_gap < MIN_HULL_CLEARANCE_M,
                "observed_ship_contact":self.min_gap <= 0,
                "min_hull_gap_m":self.min_gap,"min_foundation_gap_m":self.min_foundation,
                "survey":ledger,"repaired_coverage_m":self.a.repaired_m,"reentry_distance_m":self.a.reentry_m,
                "repair_passes":self.a.repairs,"transport":self.c.records,
                "c_phase":self.c.phase,"a_phase":self.a.phase,"retries":self.c.retries,
                "total_service_delay_s":sum(r["late_s"] for r in self.c.records),
                "c_distance_m":self.motions["C"].travelled,
                "background_completed":sorted(self.finished),"intervention_steps":self.interventions}
