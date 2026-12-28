"""Stage 5, first question: does the light drone cope with wind and a payload? No training here.

Run: uv run learning/s5/s5_01_wind_payload.py
The pilot from stage 4 flies the same 100 routes with a landing on flat ground in four conditions. The rules for a good
landing are the ones from stage 4. Then the 3D window shows a few flights with wind and payload together.
The arrow above the start shows where the wind blows. Close the window to finish.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
sys.path.append(str(Path(__file__).parent.parent / "s4"))  # the pilot and one landing flight come from stage 4
from s4.s4_06_route_exam import NETWORKS, ROOT, load_network
from s4.s4_07_landing_test import WAIT_AFTER_LANDING_S, fly_landing
from s4.s4_08_landing_exam import PILOT_SEED

from envs.landing_env import LandingEnv, random_landing_route
from live_preview import draw_route
from envs.point_env import START_HEIGHT_M
from envs.route_env import SLIDE_S

SEED = 100
ROUTES = 100
WIND_M_S = 8.0  # steady, without gusts, from a new random direction on every route
PAYLOAD_KG = 1.0
WINDOW_ROUTES = 3

# name: (wind in m/s, payload in kg). Each changes one thing, only the last one changes both.
CONDITIONS = {
    "calm": (0.0, 0.0),
    "wind": (WIND_M_S, 0.0),
    "payload": (0.0, PAYLOAD_KG),
    "wind + payload": (WIND_M_S, PAYLOAD_KG),
}

RESULTS_DIR = ROOT / "results" / "s5_01_wind_payload"


def make_flights():
    """The same routes and wind directions for every condition."""
    rng = np.random.default_rng(SEED)
    return [(random_landing_route(rng), rng.uniform(-np.pi, np.pi)) for _ in range(ROUTES)]


def make_env(payload_kg):
    env = LandingEnv()
    body = env.model.body("x2")
    scale = 1.0 + payload_kg / float(body.mass[0])
    body.mass[0] *= scale
    # MuJoCo works out the size of the drone, and so the push of the wind, from inertia / mass. With a larger mass alone
    # the drone would shrink and feel less wind. Scaling both keeps its size. It means a payload spread over the drone.
    body.inertia[:] *= scale
    return env


def set_wind(env, wind_m_s, direction_rad):
    env.model.opt.wind[:] = [wind_m_s * np.cos(direction_rad), wind_m_s * np.sin(direction_rad), 0.0]


def fly_condition(name):
    torch.set_num_threads(1)
    wind_m_s, payload_kg = CONDITIONS[name]
    env, network = make_env(payload_kg), load_network(PILOT_SEED)
    flights = []
    for route, direction_rad in make_flights():
        set_wind(env, wind_m_s, direction_rad)
        flight = fly_landing(env, network, route)
        flights.append({"wind_direction_deg": round(float(np.degrees(direction_rad))), "checkpoints": env.reached, **flight})
    return {"condition": name, "wind_m_s": wind_m_s, "payload_kg": payload_kg, "flights": flights}


def show_flights():
    wind_m_s, payload_kg = CONDITIONS["wind + payload"]
    env, network = make_env(payload_kg), load_network(PILOT_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -15
        for route, direction_rad in make_flights()[:WINDOW_ROUTES]:
            if not viewer.is_running():
                return
            set_wind(env, wind_m_s, direction_rad)
            draw_route(viewer, route)
            arrow = viewer.user_scn.geoms[viewer.user_scn.ngeom]
            from_m = np.array([0.0, 0.0, START_HEIGHT_M + 1.0])
            mujoco.mjv_initGeom(arrow, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3),
                                mat=np.eye(3).flatten(), rgba=[1.0, 1.0, 1.0, 0.8])
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.05, from_m, from_m + env.model.opt.wind / 5.0)
            viewer.user_scn.ngeom += 1
            flight = fly_landing(env, network, route, viewer)
            print(f"   3D window: {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    names = [name for name in CONDITIONS if name in sys.argv[1:]] or list(CONDITIONS)  # no names given: all conditions
    print(f"{ROUTES} routes with a landing, wind {WIND_M_S} m/s, payload {PAYLOAD_KG} kg", flush=True)
    with ProcessPoolExecutor(max_workers=len(names)) as pool:
        tests = list(pool.map(fly_condition, names))

    print("condition       landed      all checkpoints  median time [s]  failures")
    for test in tests:
        good = [flight for flight in test["flights"] if flight["result"] == "landed"]
        failures = [flight["result"] for flight in test["flights"] if flight["result"] != "landed"]
        test["landed"] = len(good)
        test["all_checkpoints"] = sum(flight["checkpoints"] == 8 for flight in test["flights"])
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        median_s = np.median([flight["time_s"] for flight in good]) if good else np.nan
        print(f"{test['condition']:14}  {len(good):3} of {ROUTES}  {test['all_checkpoints']:15}  {median_s:15.1f}  {reasons}")

    if len(names) == len(CONDITIONS):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result = {"experiment": "s5_01_wind_payload", "seed": SEED, "networks": NETWORKS, "pilot_seed": PILOT_SEED,
                  "slide_s": SLIDE_S, "tests": tests}
        result_path = RESULTS_DIR / f"s5_01_wind_payload_{datetime.now():%Y%m%d_%H%M%S}.json"
        result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print("Saved:", result_path, flush=True)
        show_flights()
