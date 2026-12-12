"""Onboard task executives. Methods accept only the own mission, chart and sensor view."""
import math
from .control import angle_delta
from .perception import closest_approach
from .planning import Planner, TurnPath, offset_point
from .tasks import CoverageLedger


def bearing(p, goal):
    return math.atan2(goal[1]-p[1], goal[0]-p[0])


def track(own, goal, speed, offset=0):
    course = bearing(own["position"], goal) + offset
    return {"target_speed": speed, "target_course": course, "target_heading": course}


def station(own, goal, heading, reach=12):
    p = own["position"]
    factor = min(1, reach / max(.001, math.dist(p, goal)))
    return {"hold_position": [a + factor*(b-a) for a, b in zip(p, goal)], "hold_heading": heading}


def brake(own):
    return {"target_speed": 0.0, "target_heading": own["heading"]}


def approach_speed(distance, deceleration, lag):
    # Invert d = lag*v + v²/(2*a), reserving room for actuator response.
    return math.sqrt((deceleration*lag)**2 + 2*deceleration*max(0,distance)) - deceleration*lag


def risk(view, course, speed):
    gap = closest_approach(view, [speed*math.cos(course), speed*math.sin(course)])
    return "danger" if gap < 5 else "near" if gap < 18 else "clear"


class Transport:
    def __init__(self, chart, home, stops, limits, response_s):
        self.chart, self.home, self.stops = chart, list(home), stops
        self.planner = Planner(chart)
        self.index = 0
        self.phase = "voyage"
        self.service = 0
        self.records, self.events = [], []
        self.path = []
        self.retries = 0
        self.wait_started = None
        self.facility = None
        self.first_service = None
        self.berth_started = None
        self.limits, self.response_s = limits, response_s
        self.approach = None

    @property
    def stop(self):
        return self.stops[self.index] if self.index < len(self.stops) else None

    def gate(self):
        if not self.stop:
            return self.home
        # Nominal rendezvous south of the public turbine position. The actual
        # boat landing is read from the local sensor only when approaching.
        x, y = self.chart[self.stop["site"]]
        if self.facility:
            h = self.facility["heading"]
            return [x-45*math.cos(h), y-45*math.sin(h)]
        return [x, y-45]

    def transition(self, phase, now):
        self.events.append({"t": now, "from": self.phase, "to": phase,
                            "site": self.stop["site"] if self.stop else "base"})
        if phase == "berth":
            self.berth_started = now
        self.phase, self.path = phase, []
        self.approach = None

    def target(self):
        if self.phase in ("berth", "service"):
            return self.facility["landing"]
        return self.gate()

    def prepare(self, view, now):
        own = view["own"]
        if self.stop and self.stop["site"] in view["facilities"]:
            observed = view["facilities"][self.stop["site"]]
            if observed != self.facility:
                previous_gate = self.gate()
                self.facility = observed
                if math.dist(previous_gate,self.gate()) > .01:
                    self.path = []
                    self.approach = None
        goal = self.target()
        if self.phase in ("voyage", "return"):
            if not self.path:
                self.path = self.planner.route(own["position"], goal)[1:]
        d = math.dist(own["position"], goal)
        course = bearing(own["position"], self.path[0] if self.path else goal)
        traffic = risk(view, course, min(3.6, max(.4, d/6)))
        dock = self.phase in ("berth", "service", "exit", "abort")
        skill = "berth" if dock else "voyage"
        if self.phase in ("exit", "abort"):
            options = ("approach", "creep")
        elif self.phase in ("berth", "service"):
            options = ("stabilize",) if d < .8 else ("approach", "creep")
            if traffic != "clear":
                options += ("abort",)
        else:
            ready = (self.phase == "voyage" and self.facility and d <= 3 and own["speed"] <= .65
                     and abs(angle_delta(self.facility["heading"], own["heading"])) < math.radians(15))
            options = ("advance", "slow")
            if traffic != "clear":
                options = ("slow", "starboard", "wait", "advance")
            if ready and traffic != "danger":
                options = ("request", "wait")
        # Bound voluntary waiting only when a locally feasible movement exists.
        # The physics-rate safety layer can still stop any selected motion.
        if ("wait" in options and traffic != "danger" and self.wait_started is not None
                and now-self.wait_started >= 24):
            options = tuple(action for action in options if action != "wait")
        deadline = self.stop["window"][1]-now if self.stop else math.inf
        nearest = min(view["contacts"].values(), key=lambda v: math.dist(own["position"], v["position"]), default=None)
        sector = round(angle_delta(bearing(own["position"], nearest["position"]),own["heading"])/(.25*math.pi)) if nearest else 0
        alignment = abs(angle_delta(self.facility["heading"], own["heading"])) if self.facility else 0
        next_slack = math.inf
        if self.index+1 < len(self.stops):
            next_stop = self.stops[self.index+1]
            future_leg = math.dist(self.chart[self.stop["site"]], self.chart[next_stop["site"]])
            next_slack = next_stop["window"][1] - now - (d+future_leg)/3.6 - max(0,self.stop["service_s"]-self.service)
        state = "|".join(map(str, (self.phase, traffic, len(view["contacts"]), d<4, d<28,
                                   own["speed"]<.65, alignment<.12, sector, deadline<60, next_slack<90, len(self.stops)-self.index)))
        return skill, state, options

    def command(self, view, action, now):
        own = view["own"]
        pos = own["position"]
        if self.phase == "complete":
            return station(own, self.home, own["heading"])
        if action == "wait":
            if self.wait_started is None:
                self.wait_started = now
        else:
            self.wait_started = None
        if action == "request" and self.phase == "voyage":
            self.transition("berth", now)
            action = "approach"
        if action == "abort" and self.phase in ("berth", "service"):
            self.abort(now)
        goal = self.target()
        heading = self.facility["heading"] if self.facility else own["heading"]
        if self.phase in ("berth", "service", "exit", "abort"):
            if self.phase == "abort" and own["speed"] > .7:
                return brake(own)
            return station(own, goal, heading, 3 if action == "creep" else 12)
        # A 4 s decision can span the whole waypoint acceptance disk. Advance
        # the reference at the physical rate, once the next leg is clear.
        while len(self.path) > 1:
            distance = math.dist(pos,self.path[0])
            if distance < 3 or (distance < 25 and self.planner.clear(pos,self.path[1])):
                self.path.pop(0)
            else:
                break
        waypoint = self.path[0] if self.path else goal
        d = math.dist(pos, waypoint)
        if action == "wait":
            return brake(own)
        speed = 1.4 if action == "slow" else 3.6
        if len(self.path) <= 1 and d < 75:
            if not self.stop:
                if d < 3 and own["speed"] <= .65:
                    return station(own, self.home, own["heading"])
                return track(own,goal,min(speed,approach_speed(d-.3,self.limits["deceleration"]*.6,self.response_s),.05+d*.055),
                             -.42 if action=="starboard" and d>12 else 0)
            h = self.facility["heading"] if self.facility else math.pi/2
            aligned = abs(angle_delta(h,own["heading"])) <= math.radians(12)
            if self.facility and d <= 2 and aligned:
                return brake(own)
            radius = max(self.limits["min_turn_radius"]*1.4, 2.0/math.radians(self.limits["max_yaw_rate_deg"]))
            lead = offset_point(goal,h,-2*radius)
            if self.approach is None:
                self.approach = TurnPath.connect(pos,own["heading"],lead,h,radius,self.planner.clear)
                if self.approach:
                    self.approach.points.append(tuple(goal))
            if self.approach:
                point = self.approach.lookahead(pos,12)
                if self.approach.index >= len(self.approach.points)-2:
                    remaining = (goal[0]-pos[0])*math.cos(h) + (goal[1]-pos[1])*math.sin(h)
                    cross = -(pos[0]-goal[0])*math.sin(h) + (pos[1]-goal[1])*math.cos(h)
                    point = offset_point(goal,h,9-remaining)
                    speed = min(speed,1.15, max(0,.15*remaining), approach_speed(remaining,self.limits["deceleration"]*.6,self.response_s))
                    if remaining < 1 and (abs(cross)>1.8 or not aligned):
                        self.approach = None
                else:
                    speed = min(speed,1.5)
                return track(own,point,speed,-.42 if action == "starboard" else 0)
            return brake(own)
        return track(own, waypoint, speed, -.42 if action == "starboard" else 0)

    def abort(self, now):
        self.service, self.first_service = 0, None
        self.retries += 1
        self.transition("abort", now)

    def after_step(self, own, now, dt):
        if self.phase == "complete":
            return
        d = math.dist(own["position"], self.target())
        if self.phase in ("berth", "service"):
            stable = (d <= .7 and own["speed"] <= .22
                      and abs(angle_delta(own["heading"], self.facility["heading"])) <= math.radians(7)
                      and math.dist(own["position"], self.chart[self.stop["site"]]) <= self.facility["work_radius"])
            if self.phase == "berth" and not stable and now-self.berth_started >= 100:
                self.abort(now)
                return
            if stable and now-dt >= self.stop["window"][0]:
                if self.first_service is None:
                    self.first_service = now-dt
                    self.transition("service", now)
                self.service += dt
                if self.service + 1e-8 >= self.stop["service_s"]:
                    self.records.append({"site":self.stop["site"], "start_s":self.first_service,
                                         "end_s":now, "valid_s":self.service,
                                         "late_s":max(0, self.first_service-self.stop["window"][1])})
                    self.transition("exit", now)
            elif self.phase == "service":
                self.abort(now)
        elif self.phase in ("exit", "abort") and d < 1.5 and own["speed"] < .45:
            if self.phase == "exit":
                self.index += 1
                self.facility = None
            self.first_service, self.service = None, 0
            self.transition("voyage" if self.stop else "return", now)
        elif self.phase == "return" and d < 1 and own["speed"] < .22:
            self.transition("complete", now)


class Survey:
    def __init__(self, segments, quality, *, radius=8, chart=None):
        self.ledger = CoverageLedger(segments, quality, "A")
        self.ids = list(self.ledger.segments)
        self.index, self.repairs = 0, 0
        self.phase = "measure"
        self.reentry = None
        self.interrupted = False
        self.furthest = dict.fromkeys(self.ids, 0.0)
        self.repair_frontier = 0.0
        self.repair_positioning = False
        self.reentry_m = self.repaired_m = 0.0
        self.radius = radius
        self.planner = Planner(chart or {}, clearance=15)
        self.connector = None
        self.finish_position = None

    @property
    def segment(self):
        return self.ledger.segments[self.ids[self.index]]

    def prepare(self, view):
        own = view["own"]
        segment = self.segment
        course = bearing(segment["start"], segment["end"])
        traffic = risk(view, course, 1.5)
        if self.phase == "recover":
            options = ("recover",)
        elif traffic == "danger":
            options = ("slow", "interrupt", "measure")
        else:
            options = ("measure", "slow") if traffic == "near" else ("measure",)
        along, _ = self.ledger.projection(segment["id"], own["position"])
        near_end = segment["length"]-along < 20
        return "survey", f"{self.phase}|{traffic}|{self.interrupted}|{near_end}", options

    def begin_repair(self, count=True):
        s = self.segment
        missing = self.ledger.gaps(s["id"])
        if not missing:
            return
        gap = missing[0][0]
        h = bearing(s["start"], s["end"])
        lead = self.ledger.quality["lead_distance_m"]
        self.reentry = [s["start"][0]+(gap-lead)*math.cos(h), s["start"][1]+(gap-lead)*math.sin(h)]
        self.phase = "recover"
        self.connector = None
        self.repairs += int(count)
        self.repair_positioning = count
        self.repair_frontier = self.furthest[s["id"]] if count else 0.0

    def command(self, view, action):
        own = view["own"]
        s = self.segment
        h = bearing(s["start"], s["end"])
        if self.phase == "complete":
            if self.finish_position is None:
                if own["speed"] > .25:
                    return brake(own)
                self.finish_position = tuple(own["position"])
            return station(own,self.finish_position,h)
        if action == "interrupt":
            self.interrupted = True
            return brake(own)
        if self.interrupted:
            self.interrupted = False
            self.begin_repair()
        if self.phase == "recover":
            if self.connector is None:
                self.connector = TurnPath.connect(own["position"],own["heading"],self.reentry,h,self.radius,self.planner.clear)
                if self.connector is None:
                    return brake(own)
                self.connector.points.append(offset_point(self.reentry,h,self.ledger.quality["lead_distance_m"]))
            point = self.connector.lookahead(own["position"],5)
            along, cross = self.ledger.projection(s["id"],own["position"])
            entry, _ = self.ledger.projection(s["id"],self.reentry)
            if (self.connector.index >= len(self.connector.points)-2 and cross < self.ledger.quality["cross_track_tolerance"]
                    and abs(angle_delta(own["heading"],h)) < math.radians(self.ledger.quality["heading_tolerance_deg"])):
                self.phase = "measure"
            elif self.connector.index >= len(self.connector.points)-2 and along > entry+self.ledger.quality["lead_distance_m"]:
                self.connector = None
                return brake(own)
            else:
                return track(own,point,1.5)
        along, _ = self.ledger.projection(s["id"], own["position"])
        look = [s["start"][0]+(along+9)*math.cos(h), s["start"][1]+(along+9)*math.sin(h)]
        return track(own, look, .65 if action == "slow" else 1.5)

    def after_step(self, before, after, dt):
        if self.phase == "recover" and self.repair_positioning:
            self.reentry_m += math.dist(before["position"], after["position"])
        if self.phase != "measure":
            return
        sid = self.segment["id"]
        along, _ = self.ledger.projection(sid, after["position"])
        self.furthest[sid] = max(self.furthest[sid], min(along,self.segment["length"]))
        if self.interrupted:
            return
        # Only newly validated coverage in a previously traversed interval is repair.
        def covered_before_frontier():
            return sum(max(0,min(end,self.repair_frontier)-start) for start,end in self.segment["covered"])
        previous = covered_before_frontier() if self.repair_frontier else 0
        updated = self.ledger.record(sid, before, after, True, dt)
        if updated and self.repair_frontier:
            self.repaired_m += covered_before_frontier()-previous
        if along >= self.segment["length"]+.2:
            if self.ledger.complete(sid):
                if self.index+1 == len(self.ids):
                    self.phase = "complete"
                    return
                self.index += 1
                self.begin_repair(count=False)
            else:
                self.begin_repair()
