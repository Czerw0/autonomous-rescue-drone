"""Stage 5: how does the pilot cope with gusts? No training here.

Run: uv run learning/s5/s5_04_gusts.py          the test, then a few flights in the 3D window
     uv run learning/s5/s5_04_gusts.py window   only the 3D window
The same routes, wind (0-20 knots), payload (0-1 kg) and moments of the gusts are flown with gusts of different strength.
The arrow above the drone shows the wind of this moment: white without a gust, red at a full gust, longer = stronger.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import torch
from s5_02_train_weather import ROOT, WAIT_AFTER_LANDING_S, fly_landing
from stable_baselines3 import PPO

from envs.landing_env import random_landing_route
from envs.route_env import CHECKPOINT_RADIUS_M, SLIDE_S
from envs.weather import GustLandingEnv, gust_part, random_gusts, random_weather
from live_preview import draw_route

PILOT = "s5_02_train_weather/s5_02_train_weather_20261227_150148_A_seed2"  # sees its last motor settings
SEED = 108
FLIGHTS = 200
GUSTS_KNOTS = [0, 5, 10, 20]
WINDOW_GUST_KNOTS = 20
WINDOW_FLIGHTS = 4

RESULTS_DIR = ROOT / "results" / "s5_04_gusts"


def load_pilot():
    return PPO.load(ROOT / "models" / f"{PILOT}.zip", device="cpu")


def make_flights():
    """The same for every strength of the gusts."""
    rng = np.random.default_rng(SEED)
    return [(random_landing_route(rng), random_weather(rng), random_gusts(rng)) for _ in range(FLIGHTS)]


def fly_test(gust_knots):
    torch.set_num_threads(1)
    env, pilot = GustLandingEnv(see_last_action=True), load_pilot()
    flights = []
    for route, (wind_knots, direction_rad, payload_kg), gusts in make_flights():
        env.set_gusts(wind_knots, direction_rad, payload_kg, gust_knots, gusts)
        flight = fly_landing(env, pilot, route)
        flights.append({"wind_knots": round(wind_knots, 1), "payload_kg": round(payload_kg, 2), "checkpoints": env.reached,
                        "gust_at_end": round(gust_part(gusts, flight["time_s"]), 2), **flight})
    return {"gust_knots": gust_knots, "flights": flights}


class WindWindow:
    """The 3D window with an arrow of the current wind above the drone. fly_landing uses it like a normal window."""

    def __init__(self, viewer, env):
        self.viewer, self.env = viewer, env
        self.is_running = viewer.is_running

    def sync(self):
        scene, env = self.viewer.user_scn, self.env
        part = gust_part(env.gusts, env.data.time)
        from_m = env.position_m() + [0.0, 0.0, 0.6]
        arrow = scene.geoms[2 * len(env.route)]  # after the balls and lines of the route
        mujoco.mjv_initGeom(arrow, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3),
                            mat=np.eye(3).flatten(), rgba=[1.0, 1.0 - part, 1.0 - part, 0.9])
        mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, from_m, from_m + env.model.opt.wind / 10.0)
        scene.ngeom = 2 * len(env.route) + 1
        self.viewer.sync()


def show_flights():
    env, pilot = GustLandingEnv(see_last_action=True), load_pilot()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -15
        for route, (wind_knots, direction_rad, payload_kg), gusts in make_flights()[:WINDOW_FLIGHTS]:
            if not viewer.is_running():
                return
            env.set_gusts(wind_knots, direction_rad, payload_kg, WINDOW_GUST_KNOTS, gusts)
            draw_route(viewer, route)
            flight = fly_landing(env, pilot, route, WindWindow(viewer, env))
            print(f"   3D window: wind {wind_knots:.0f} knots, gusts +{WINDOW_GUST_KNOTS}, payload {payload_kg:.1f} kg: {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


def run_test():
    print(f"{FLIGHTS} flights for each strength of the gusts", flush=True)
    with ProcessPoolExecutor(max_workers=len(GUSTS_KNOTS)) as pool:
        tests = list(pool.map(fly_test, GUSTS_KNOTS))
    print("gusts [knots]  landed      failures")
    for test in tests:
        failures = [flight["result"] for flight in test["flights"] if flight["result"] != "landed"]
        test["landed"] = FLIGHTS - len(failures)
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        print(f"{'+' + str(test['gust_knots']):>13}  {test['landed']:3} of {FLIGHTS}  {reasons}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s5_04_gusts", "seed": SEED, "pilot": PILOT, "checkpoint_radius_m": CHECKPOINT_RADIUS_M,
              "slide_s": SLIDE_S, "tests": tests}
    result_path = RESULTS_DIR / f"s5_04_gusts_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode != "window":
        run_test()
    if mode != "test":
        show_flights()
