"""Post-voyage metrics for a frozen policy evaluated on paired scenario seeds."""
from statistics import fmean

from .simulation import MIN_HULL_CLEARANCE_M, Simulation
from .training import rollout


def aggregate(voyages):
    if not voyages:
        raise ValueError("评价至少需要一个航次。")
    total = len(voyages)
    successes = [v for v in voyages if v["completed"]]
    violations = sum(v["hull_clearance_violation"] for v in voyages)
    contacts = sum(v["observed_ship_contact"] for v in voyages)
    return {
        "voyages": total,
        "successful_voyages": len(successes),
        "mission_success_pct": 100 * len(successes) / total,
        "clearance_violating_voyages": violations,
        "hull_clearance_violation_pct": 100 * violations / total,
        "mean_min_hull_gap_m": fmean(v["min_hull_gap_m"] for v in voyages),
        "mean_successful_c_voyage_time_s": fmean(v["c_voyage_time_s"] for v in successes) if successes else None,
        "observed_ship_contact_voyages": contacts,
        "observed_ship_contact_pct": 100 * contacts / total,
    }


def evaluate(scene, policies, missions, seeds):
    seeds = list(seeds)
    voyages, groups = [], []
    fields = ("completed", "hull_clearance_violation", "observed_ship_contact", "min_hull_gap_m",
              "c_voyage_time_s", "time_s", "timeout", "failure")
    for stops in missions:
        sites = [stop["site"] for stop in stops]
        group = []
        for seed in seeds:
            env = Simulation(scene, stops, seed=seed, record=False)
            result = rollout(env, policies)
            group.append({"sites": sites, "seed": seed, **{k: result[k] for k in fields}})
        groups.append({"sites": sites, **aggregate(group)})
        voyages.extend(group)
    return {"seeds": seeds, "hull_clearance_threshold_m": MIN_HULL_CLEARANCE_M,
            "by_mission": groups, "overall": aggregate(voyages), "voyages": voyages}
