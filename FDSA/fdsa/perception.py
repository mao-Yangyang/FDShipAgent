"""Onboard sensors. Only turbine centres belong to the shared chart."""
import math

RANGE = 50.0


def public_state(motion, radius, time):
    return {"position": list(motion.position), "heading": motion.heading,
            "velocity": list(motion.velocity), "speed": motion.speed,
            "radius": radius, "observed_at": time}


def observe(ship, states, chart, facilities):
    own = states[ship]
    position = own["position"]
    contacts = {sid: state for sid, state in states.items()
                if sid != ship and math.dist(position, state["position"]) <= RANGE}
    visible = {site: facilities[site] for site, center in chart.items()
               if math.dist(position, center) <= RANGE}
    return {"own": own, "contacts": contacts, "facilities": visible}


def closest_approach(view, velocity, horizon=18):
    """Smallest predicted envelope gap to currently observed contacts."""
    own = view["own"]
    gap = math.inf
    for target in view["contacts"].values():
        delta = [b-a for a, b in zip(own["position"], target["position"])]
        dv = [b-a for a, b in zip(velocity, target["velocity"])]
        speed2 = sum(v*v for v in dv)
        t = min(horizon, max(0, -sum(p*v for p, v in zip(delta, dv)) / speed2)) if speed2 else 0
        gap = min(gap, math.hypot(*(p+t*v for p, v in zip(delta, dv))) - own["radius"] - target["radius"])
    return gap


def contact_geometry(view):
    """Bearings in the vessel frame, counterclockwise from the bow is port."""
    own = view["own"]
    result = {}
    for sid, target in view["contacts"].items():
        dx, dy = [b-a for a,b in zip(own["position"],target["position"])]
        angle = math.remainder(math.atan2(dy, dx)-own["heading"], math.tau)
        degrees = math.degrees(angle)
        side = "ahead" if abs(degrees)<5 else "astern" if abs(degrees)>175 else "port" if angle>0 else "starboard"
        result[sid] = {"range_m":round(math.hypot(dx,dy),2),"relative_bearing_deg_port_positive":round(degrees,2),
                       "side":side}
    return result
