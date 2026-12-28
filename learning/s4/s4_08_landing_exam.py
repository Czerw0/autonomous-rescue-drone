"""Stage 4, exam of the landing: 100 new routes that end on flat ground and 100 that end on a slope.

Run: uv run learning/s4/s4_08_landing_exam.py
One network, the pilot chosen by Karol. Then the 3D window shows a few landings on slopes. Close the window to finish.
Run the exam once: a network or a setting changed after seeing this result needs another exam seed.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import torch
from s4_06_route_exam import NETWORKS, ROOT, load_network
from s4_07_landing_test import WAIT_AFTER_LANDING_S, fly_landing

from envs.landing_env import ZONE_RADIUS_M, LandingEnv, random_landing_route, random_uphill
from live_preview import draw_route
from envs.route_env import SLIDE_S

PILOT_SEED = 1  # the best network in the landing test (seed 80) together with network 2, and without delays
# Seed 81 was the exam before the legs, the rule about propellers and the calmer flight (SLIDE_S 0.6).
EXAM_SEED = 84
FLIGHTS = 100
PASS_MARK = 90
# Every slope of the second part is random between these two.
MIN_SLOPE_DEG, MAX_SLOPE_DEG = 5.0, 20.0
WINDOW_LANDINGS = 4

RESULTS_DIR = ROOT / "results" / "s4_08_landing_exam"


def make_flights(ground):
    rng = np.random.default_rng([EXAM_SEED, 0 if ground == "flat" else 1])
    flights = []
    for _ in range(FLIGHTS):
        route = random_landing_route(rng)
        slope_deg = rng.uniform(MIN_SLOPE_DEG, MAX_SLOPE_DEG) if ground == "slope" else 0.0
        flights.append((route, slope_deg, random_uphill(rng, route, slope_deg)))
    return flights


def fly_exam(ground):
    torch.set_num_threads(1)
    env, network = LandingEnv(), load_network(PILOT_SEED)
    flights = []
    for route, slope_deg, uphill_rad in make_flights(ground):
        flight = fly_landing(env, network, route, None, slope_deg, uphill_rad)
        flights.append({"slope_deg": round(slope_deg, 1), **flight, "end_distance_m": round(env.zone_distance_m(), 3)})
    return {"ground": ground, "flights": flights}


def show_landings():
    env, network = LandingEnv(), load_network(PILOT_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 5
        viewer.cam.elevation = -10
        for route, slope_deg, uphill_rad in make_flights("slope")[:WINDOW_LANDINGS]:
            if not viewer.is_running():
                return
            env.start_route(route, slope_deg, uphill_rad)
            draw_route(viewer, route)
            zone = viewer.user_scn.geoms[viewer.user_scn.ngeom]  # the disc is only drawn, parallel to the ground
            mujoco.mjv_initGeom(zone, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ZONE_RADIUS_M, 0.003, 0],
                                pos=route[-1], mat=env.data.geom("floor").xmat, rgba=[0.1, 0.8, 0.2, 0.6])
            viewer.user_scn.ngeom += 1
            flight = fly_landing(env, network, route, viewer, slope_deg, uphill_rad)
            viewer.sync()
            print(f"   3D window: slope {slope_deg:.0f} deg, {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"Exam of network {PILOT_SEED}: {FLIGHTS} landings on flat ground and {FLIGHTS} on slopes", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        exams = list(pool.map(fly_exam, ["flat", "slope"]))

    print("ground  landed      median time [s]  touch speed [m/s]  largest end distance [cm]  failures")
    for exam in exams:
        good = [flight for flight in exam["flights"] if flight["result"] == "landed"]
        failures = [flight["result"] for flight in exam["flights"] if flight["result"] != "landed"]
        exam["landed"] = len(good)
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        numbers = [[flight[name] for flight in good] or [np.nan] for name in ("time_s", "touch_speed_m_s", "end_distance_m")]
        print(f"{exam['ground']:6}  {len(good):3} of {FLIGHTS}  {np.median(numbers[0]):15.1f}  {np.median(numbers[1]):17.2f}"
              f"  {100 * max(numbers[2]):25.1f}  {reasons}")
    passed = all(exam["landed"] >= PASS_MARK for exam in exams)
    print(f"Pass mark {PASS_MARK} of {FLIGHTS} on both grounds: {'passed' if passed else 'not passed'}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_08_landing_exam", "exam_seed": EXAM_SEED, "networks": NETWORKS, "pilot_seed": PILOT_SEED,
              "slope_deg": [MIN_SLOPE_DEG, MAX_SLOPE_DEG], "slide_s": SLIDE_S, "pass_mark": PASS_MARK, "exams": exams}
    result_path = RESULTS_DIR / f"s4_08_landing_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)
    show_landings()
