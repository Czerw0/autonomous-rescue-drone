"""Stage 4: do the route networks land? 8 checkpoints, then a landing in a 15 cm zone. No training here.

Run: uv run learning/s4/s4_07_landing_test.py
First 100 routes for each network, then the 3D window shows a few landings of every network. The green disc is the zone.
Close the window to finish.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import torch
from s4_06_route_exam import NETWORK_SEEDS, NETWORKS, ROOT, load_network

from envs.landing_env import (MAX_LAST_HEIGHT_M, MAX_TOUCH_SPEED_M_S, MAX_TOUCH_TILT_DEG, MIN_LAST_HEIGHT_M, ZONE_RADIUS_M,
                              LandingEnv, random_landing_route)
from live_preview import draw_route

VALIDATION_SEED = 80  # routes for comparing versions, not for the final exam
ROUTES = 100
WINDOW_ROUTES = 2  # for each network
WAIT_AFTER_LANDING_S = 1.5

RESULTS_DIR = ROOT / "results" / "s4_07_landing_test"


def why_failed(env, crashed):
    if not crashed:
        return "too slow"
    if not env.touched:
        return "fell over in the air"
    if env.propeller_hit:
        return "propeller hit the ground"
    if not env.over_zone():
        return "touched before the last checkpoint"
    if env.touch_distance_m > ZONE_RADIUS_M:
        return "outside the zone"
    if env.touch_speed_m_s > MAX_TOUCH_SPEED_M_S:
        return "too fast"
    return "too tilted"


def why_not_standing(env):
    return "propeller hit the ground" if env.propeller_hit else "bounced off or slid away"


def fly_landing(env, network, route, viewer=None, slope_deg=0.0, uphill_rad=0.0):
    env.start_route(route, slope_deg, uphill_rad)
    crashed = landed = finished = False
    wall_start_s = time.perf_counter()
    while not (crashed or landed or finished):
        action, _ = network.predict(env.observation(), deterministic=True)
        crashed, landed, finished = env.advance(action)
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
            if ahead_s > 0:
                time.sleep(ahead_s)
    flight = {
        "time_s": round(float(env.data.time), 2),
        "touch_speed_m_s": round(env.touch_speed_m_s, 3) if env.touched else None,
        "touch_tilt_deg": round(env.touch_tilt_deg, 1) if env.touched else None,
        "touch_distance_m": round(env.touch_distance_m, 3) if env.touched else None,
    }
    if landed:
        flight["result"] = "landed" if env.stands_still() else why_not_standing(env)
    else:
        flight["result"] = why_failed(env, crashed)
    return flight


def test_network(network_seed):
    torch.set_num_threads(1)
    env, network = LandingEnv(), load_network(network_seed)
    rng = np.random.default_rng(VALIDATION_SEED)
    return {"network_seed": network_seed, "flights": [fly_landing(env, network, random_landing_route(rng)) for _ in range(ROUTES)]}


def show_landings():
    env = LandingEnv()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -20
        for network_seed in NETWORK_SEEDS:
            network = load_network(network_seed)
            rng = np.random.default_rng(VALIDATION_SEED)
            for _ in range(WINDOW_ROUTES):
                if not viewer.is_running():
                    return
                route = random_landing_route(rng)
                draw_route(viewer, route)
                zone = viewer.user_scn.geoms[viewer.user_scn.ngeom]  # the disc is only drawn
                mujoco.mjv_initGeom(zone, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ZONE_RADIUS_M, 0.003, 0],
                                    pos=route[-1], mat=np.eye(3).flatten(), rgba=[0.1, 0.8, 0.2, 0.6])
                viewer.user_scn.ngeom += 1
                flight = fly_landing(env, network, route, viewer)
                viewer.sync()
                print(f"   3D window: network {network_seed}, {flight['result']}", flush=True)
                time.sleep(WAIT_AFTER_LANDING_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"{ROUTES} routes with a landing for each of {len(NETWORK_SEEDS)} networks", flush=True)
    with ProcessPoolExecutor(max_workers=len(NETWORK_SEEDS)) as pool:
        tests = list(pool.map(test_network, NETWORK_SEEDS))

    print("network  landed      median time [s]  touch speed [m/s]  distance from the middle [cm]  tilt [deg]  failures")
    for test in tests:
        good = [flight for flight in test["flights"] if flight["result"] == "landed"]
        failures = [flight["result"] for flight in test["flights"] if flight["result"] != "landed"]
        test["landed"] = len(good)
        numbers = [np.median([flight[name] for flight in good]) if good else np.nan
                   for name in ("time_s", "touch_speed_m_s", "touch_distance_m", "touch_tilt_deg")]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        print(f"{test['network_seed']:7}  {len(good):3} of {ROUTES}  {numbers[0]:15.1f}  {numbers[1]:17.2f}"
              f"  {100 * numbers[2]:29.1f}  {numbers[3]:10.1f}  {reasons}")
    print("Medians are only from good landings.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_07_landing_test", "validation_seed": VALIDATION_SEED, "networks": NETWORKS,
              "max_touch_speed_m_s": MAX_TOUCH_SPEED_M_S, "max_touch_tilt_deg": MAX_TOUCH_TILT_DEG, "zone_radius_m": ZONE_RADIUS_M,
              "last_checkpoint_height_m": [MIN_LAST_HEIGHT_M, MAX_LAST_HEIGHT_M], "tests": tests}
    result_path = RESULTS_DIR / f"s4_07_landing_test_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)
    show_landings()
