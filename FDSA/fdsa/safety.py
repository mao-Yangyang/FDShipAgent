"""Onboard short-horizon manoeuvre checks using own dynamics and local observations."""
import copy
import math

from .agents import bearing, brake
from .perception import closest_approach
from .planning import offset_point, point_segment_distance


def forecast(view, command, motion, horizon=14):
    # Only the onboard plant is copied. Observed neighbours keep their measured
    # ground velocities; neither their controllers nor future missions are known.
    trial = copy.deepcopy(motion)
    targets = [(tuple(c["position"]), c["velocity"], c["radius"]+view["own"]["radius"])
               for c in view["contacts"].values()]
    foundations = [(f["center"], f["foundation_radius"]+view["own"]["radius"])
                   for f in view["facilities"].values()]
    dt = .2
    worst = final = math.inf
    for i in range(round(horizon/dt)):
        previous = trial.position
        trial.step(command,dt)
        final = math.inf
        for p,v,radius in targets:
            before = [previous[j]-p[j]-i*dt*v[j] for j in (0,1)]
            after = [trial.position[j]-p[j]-(i+1)*dt*v[j] for j in (0,1)]
            final = min(final, point_segment_distance((0,0),before,after)-radius)
        for center,radius in foundations:
            # The 5 m traffic planning margin corresponds to 0.75 m at a fixed foundation.
            final = min(final,point_segment_distance(center,previous,trial.position)-radius+4.25)
        worst = min(worst,final)
    return worst, final


class LocalShield:
    def __init__(self):
        self.manoeuvre = None
        self.next_check = 0
        self.contacts = ()
        self.nominal_key = None

    def command(self, view, nominal, motion, now):
        own = view["own"]
        course = nominal.get("target_course", own["heading"])
        speed = nominal.get("target_speed", 0.)
        if "hold_position" in nominal:
            goal = nominal["hold_position"]
            course = bearing(own["position"],goal)
            speed = min(motion.controller.settings["hold_speed_mps"], math.dist(own["position"],goal)*.3)
        velocity = (speed*math.cos(course),speed*math.sin(course))
        stopping = own["speed"]*2 + own["speed"]**2/(2*motion.limits["deceleration"])
        projected = offset_point(own["position"],own["heading"],stopping)
        near_fixed = any(point_segment_distance(f["center"],own["position"],projected)
                         < own["radius"]+f["foundation_radius"]+1 for f in view["facilities"].values())
        margin = min(closest_approach(view,velocity),closest_approach(view,own["velocity"]))
        if margin > (10 if self.manoeuvre else 8) and not near_fixed:
            self.manoeuvre = None
            self.next_check = now
            return nominal
        contacts = tuple(sorted(view["contacts"]))
        key = ("hold_position" in nominal, round(speed), round(course/.35))
        if now < self.next_check and contacts == self.contacts and key == self.nominal_key:
            return self.manoeuvre or nominal
        self.contacts, self.nominal_key = contacts,key
        self.next_check = now+1
        nominal_score = forecast(view,nominal,motion)
        if nominal_score[0] >= (7 if self.manoeuvre else 5):
            self.manoeuvre = None
            return nominal
        best, score = nominal, nominal_score
        candidates = []
        for offset in (-.75, .75, -1.25, 1.25):
            heading = own["heading"]+offset
            candidates.append({"target_course":heading, "target_speed":min(motion.limits["max_speed"],max(1.2,min(2.5,own["speed"])))})
        candidates.append(brake(own))
        if self.manoeuvre is not None and (self.manoeuvre["target_speed"] > 0 or own["speed"] > .45):
            candidates.insert(0,self.manoeuvre)
        for candidate in candidates:
            candidate_score = forecast(view,candidate,motion)
            if candidate_score[0] >= 6:
                best = candidate
                break
            if candidate_score > score:
                best,score = candidate,candidate_score
        self.manoeuvre = best if best != nominal else None
        return best
