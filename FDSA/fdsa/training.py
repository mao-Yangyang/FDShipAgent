"""Online tabular Q-learning and optional paired complete-voyage preference feedback."""
import copy
import random
from .simulation import Simulation


def act(env, policies, rng=None, epsilon=0):
    return {sid:policies.choose(d, rng, epsilon) for sid,d in env.decisions().items()}


def rollout(env, policies):
    while not env.done:
        env.step(act(env, policies))
    return env.summary()


def counterfactual(env, policies, first):
    branch = copy.deepcopy(env)
    branch.record = False
    branch.min_gap = branch.min_foundation = float("inf")
    before = branch.motions["C"].travelled
    repaired, reentry = branch.a.repaired_m, branch.a.reentry_m
    repairs = branch.a.repairs
    samples = []
    overrides = branch.interventions["C"]
    branch.step(first)
    while not branch.done:
        if len(samples)<12:
            motion = branch.motions["C"]
            samples.append([branch.time, *[round(x,2) for x in motion.position], round(motion.speed,2)])
        branch.step(act(branch, policies))
    summary = branch.summary()
    return {"action":first["C"], "completed":summary["completed"], "failure":branch.failure,
            "timeout":summary["timeout"], "hull_gap_m":branch.min_gap, "foundation_gap_m":branch.min_foundation,
            "c_safety_interventions":branch.interventions["C"]-overrides,
            "repaired_m":branch.a.repaired_m-repaired,"reentry_m":branch.a.reentry_m-reentry,
            "survey_missing_m":summary["survey"]["missing_m"], "repair_passes":branch.a.repairs-repairs,
            "survey_invalid_s":sum(branch.a.ledger.invalid_seconds.values()),"services":branch.c.records,
            "voyage_end_s":branch.time,"c_remaining_distance_m":branch.motions["C"].travelled-before,
            "local_track_t_x_y_speed":samples}


def episode(scene, stops, policies, seed, epsilon, judge=None, audit=None, budget=1):
    env = Simulation(scene, stops, seed=seed, record=False)
    rng = random.Random(seed)
    comparison_rng = random.Random(seed+1000000)
    reviews = []
    decisions = env.decisions()
    while not env.done:
        actions = {sid:policies.choose(d,rng,epsilon) for sid,d in decisions.items()}
        bonus = 0
        c = decisions.get("C")
        if judge and len(reviews)<budget and c and c[0]=="voyage" and len(c[2])>1:
            view = env.views(env.states())["C"]
            if view["contacts"] and actions["C"] != "request":
                candidates = [dict(actions), dict(actions)]
                # Compare the executed action with another admissible choice at exactly this snapshot.
                alternatives = [a for a in c[2] if a != actions["C"]]
                candidates[1]["C"] = comparison_rng.choice(alternatives)
                comparison_rng.shuffle(candidates)
                outcomes = [counterfactual(env, policies, a) for a in candidates]
                context = {"time_s":env.time,"state":c[1],"view":view,"own_manifest":env.c.stops,
                           "active_stop":env.c.index,"phase":env.c.phase}
                verdict = judge.compare(context, outcomes)
                if verdict["preferred"]!="abstain":
                    bonus = 1.5 if verdict["preferred"]==actions["C"] else -1.5
                row = {"seed":seed,"onboard":context,"outcomes":outcomes,"verdict":verdict,
                       "executed":actions["C"],"preference_reward":bonus}
                reviews.append(row)
                if audit:
                    audit(row)
        rewards = env.step(actions)
        following = {} if env.done else env.decisions()
        for sid, decision in decisions.items():
            reward = rewards[sid] + (bonus if sid=="C" else 0)
            policies.update(decision, actions[sid], reward, following.get(sid))
        decisions = following
    return env.summary(), reviews
