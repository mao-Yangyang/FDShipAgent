"""Repeatable physical sanity experiments, not real-vessel calibration."""
import copy
import math
from .dynamics import PlanarVessel as VesselMotion


def experiment_vessel(scene):
    vessel = copy.deepcopy(next(v for v in scene["vessels"] if v["id"] == "A"))
    vessel.update(start=[0.0, 0.0], heading_deg=0, initial_speed=0.0)
    return vessel


def run_physical_checks(scene, dt=0.1):
    vessel = experiment_vessel(scene)
    cases = {}
    def record(motion, time, **extra):
        s = motion.snapshot()
        return {"time":round(time,6), **{k:s[k] for k in ("position","heading","speed","surge_mps","sway_mps","yaw_rate","thrust_n")}, **extra}

    # Positive-definite inertia, skew Coriolis and dissipative drag should not
    # generate energy in an unforced vessel (uniform water reference frame).
    m = VesselMotion(vessel)
    m.nu = [1.2, 0.2, 0.03]
    m._update_velocity()
    initial, previous = m.kinetic_energy(), m.kinetic_energy()
    increases, samples = [], []
    for i in range(round(40/dt)):
        m.step_actuators([0,0,0],dt)
        energy = m.kinetic_energy()
        increases.append(energy-previous)
        previous = energy
        samples.append(record(m,(i+1)*dt,kinetic_energy_j=energy))
    cases["unforced_dissipation"] = {"metrics":{"initial_energy_j":initial,"final_energy_j":previous,
                                                   "largest_energy_increase_j":max(increases)},"samples":samples}

    m, samples, stopping_start, stopping_distance = VesselMotion(vessel), [], None, None
    for i in range(round(100/dt)):
        t = i*dt
        target = 1.5 if t < 40 else 0.0
        if stopping_start is None and t >= 40:
            stopping_start = list(m.position)
        m.step({"target_speed":target,"target_heading":0},dt)
        if stopping_start is not None and stopping_distance is None and m.speed < .05:
            stopping_distance = math.dist(stopping_start,m.position)
        samples.append(record(m,(i+1)*dt,target_speed=target))
    cases["acceleration_braking"] = {"metrics":{"speed_at_40s_mps":samples[round(40/dt)-1]["speed"],
                                                  "first_step_speed_mps":samples[0]["speed"],
                                                  "stopping_distance_m":stopping_distance,
                                                  "final_speed_mps":m.speed},"samples":samples}

    m, samples = VesselMotion(vessel), []
    for i in range(round(175/dt)):
        rate = 0.0 if i*dt < 15 else .06
        m.step({"target_speed":1.5,"target_heading":m.heading,"target_yaw_rate":rate},dt)
        samples.append(record(m,(i+1)*dt,target_yaw_rate=rate))
    tail = [s for s in samples if s["time"] > 60]
    # Fit a circle through 3 well-separated steady-turn samples, then report
    # radial residuals for the remaining samples, rather than drawing a circle.
    p,q,r = [tail[i]["position"] for i in (0,len(tail)//3,2*len(tail)//3)]
    det = 2*(p[0]*(q[1]-r[1])+q[0]*(r[1]-p[1])+r[0]*(p[1]-q[1]))
    if abs(det) < 1e-8:
        raise ValueError("转圈实验未形成可拟合的圆弧。")
    sq = [sum(x*x for x in point) for point in (p,q,r)]
    center = [(sq[0]*(q[1]-r[1])+sq[1]*(r[1]-p[1])+sq[2]*(p[1]-q[1]))/det,
              (sq[0]*(r[0]-q[0])+sq[1]*(p[0]-r[0])+sq[2]*(q[0]-p[0]))/det]
    radii = [math.dist(s["position"],center) for s in tail]
    mean = sum(radii)/len(radii)
    cases["steady_turn"] = {"metrics":{"radius_m":mean,"radial_rmse_m":math.sqrt(sum((x-mean)**2 for x in radii)/len(radii)),
                                       "mean_yaw_rate_rad_s":sum(s["yaw_rate"] for s in tail)/len(tail)},"samples":samples}

    m, samples, direction, reversals = VesselMotion(vessel), [], 1, 0
    for i in range(round(180/dt)):
        t = i*dt
        if t > 15 and direction*m.heading >= math.radians(10):
            direction *= -1
            reversals += 1
        rate = 0 if t < 15 else direction*.06
        m.step({"target_speed":1.5,"target_heading":m.heading,"target_yaw_rate":rate},dt)
        samples.append(record(m,(i+1)*dt,target_yaw_rate=rate))
    cases["zigzag"] = {"metrics":{"reversals":reversals,"largest_heading_deg":max(abs(s["heading"])*180/math.pi for s in samples)},"samples":samples}

    m, samples = VesselMotion(vessel,{"current_velocity_mps":[0,.10]}), []
    for i in range(round(180/dt)):
        t = i*dt
        # Controlled detour forces a real off-line displacement. Returning to
        # the reference line uses the same feedback and physical dynamics.
        course = math.radians(15) if 50 <= t < 60 else math.atan2(-m.position[1],10)
        m.step({"target_speed":1.5,"target_heading":course,"target_course":course},dt)
        samples.append(record(m,(i+1)*dt,target_course=course))
    tail = [s for s in samples if s["time"] > 120]
    cases["cross_current_reentry"] = {"metrics":{"current_mps":.10,"maximum_cross_track_m":max(abs(s["position"][1]) for s in samples),
                                                  "tail_cross_track_rmse_m":math.sqrt(sum(s["position"][1]**2 for s in tail)/len(tail)),
                                                  "tail_mean_heading_deg":sum(s["heading"] for s in tail)/len(tail)*180/math.pi},"samples":samples}

    m, samples = VesselMotion(vessel,{"current_velocity_mps":[0,.12]}), []
    for i in range(round(100/dt)):
        m.step({"target_speed":0,"target_heading":0,"hold_position":[0,0],"hold_heading":0},dt)
        samples.append(record(m,(i+1)*dt))
    cases["station_keeping"] = {"metrics":{"maximum_position_error_m":max(math.hypot(*s["position"]) for s in samples),
                                            "final_position_error_m":math.hypot(*m.position),"final_speed_mps":m.speed,
                                            "final_thrust_n":list(m.thrust)},"samples":samples}
    return {"model":"fossen_3dof","parameter_status":"nominal_experiment_not_real_ship_calibration", "integration_dt_s":dt,"cases":cases}
