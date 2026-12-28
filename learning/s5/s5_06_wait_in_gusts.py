"""Stage 5: Karol's rule "do not land in a gust, wait above the zone", compared with landing at once. No training here.

Run: uv run learning/s5/s5_06_wait_in_gusts.py          the test, then a few flights in the 3D window
     uv run learning/s5/s5_06_wait_in_gusts.py window   only the 3D window
The arrow above the drone shows the wind of this moment, red = gust.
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
from s5_02_train_weather import ROOT, WAIT_AFTER_LANDING_S, fly_landing, landings
from s5_04_gusts import WindWindow
from stable_baselines3 import PPO

from envs.landing_env import random_landing_route
from envs.weather import GustLandingEnv, random_gusts, random_weather
from live_preview import draw_route

PILOT = "s5_05_train_gusts/s5_05_train_gusts_20261227_185023_seed0"  # the pilot since s5_05
SEED = 113  # new flights, not used for choosing the pilot or the rule
FLIGHTS = 200
GUSTS_KNOTS = [0, 5, 10, 20]
WINDOW_GUST_KNOTS = 20
WINDOW_FLIGHTS = 4

RESULTS_DIR = ROOT / "results" / "s5_06_wait_in_gusts"


def load_pilot():
    return PPO.load(ROOT / "models" / f"{PILOT}.zip", device="cpu")


def make_flights():
    """The same for every strength of the gusts, with and without the rule."""
    rng = np.random.default_rng(SEED)
    return [(random_landing_route(rng), random_weather(rng), random_gusts(rng)) for _ in range(FLIGHTS)]


def fly_test(gust_knots, wait):
    torch.set_num_threads(1)
    env, pilot = GustLandingEnv(wait_in_gusts=wait, see_last_action=True), load_pilot()
    flights = []
    for route, weather, gusts in make_flights():
        env.set_gusts(*weather, gust_knots, gusts)
        flight = fly_landing(env, pilot, route)
        flights.append({"wind_knots": round(weather[0], 1), "payload_kg": round(weather[2], 2), "checkpoints": env.reached, **flight})
    return {"gust_knots": gust_knots, "wait": wait, "landed": landings(flights), "flights": flights}


def show_flights():
    env, pilot = GustLandingEnv(wait_in_gusts=True, see_last_action=True), load_pilot()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -15
        for route, weather, gusts in make_flights()[:WINDOW_FLIGHTS]:
            if not viewer.is_running():
                return
            env.set_gusts(*weather, WINDOW_GUST_KNOTS, gusts)
            draw_route(viewer, route)
            flight = fly_landing(env, pilot, route, WindWindow(viewer, env))
            print(f"   3D window: wind {weather[0]:.0f} knots, gusts +{WINDOW_GUST_KNOTS}, payload {weather[2]:.1f} kg: {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


def run_test():
    print(f"{FLIGHTS} flights for each strength of the gusts, without and with the rule", flush=True)
    settings = [(gust_knots, wait) for gust_knots in GUSTS_KNOTS for wait in (False, True)]
    with ProcessPoolExecutor(max_workers=len(settings)) as pool:
        tests = list(pool.map(fly_test, *zip(*settings)))
    print("gusts [knots]  rule  landed      median time [s]  failures")
    for test in tests:
        failures = [flight["result"] for flight in test["flights"] if flight["result"] != "landed"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        median_s = np.median([flight["time_s"] for flight in test["flights"] if flight["result"] == "landed"])
        print(f"{'+' + str(test['gust_knots']):>13}  {'wait' if test['wait'] else '-':4}  {test['landed']:3} of {FLIGHTS}  {median_s:15.1f}  {reasons}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"s5_06_wait_in_gusts_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps({"experiment": "s5_06_wait_in_gusts", "seed": SEED, "pilot": PILOT, "tests": tests}, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode != "window":
        run_test()
    if mode != "test":
        show_flights()
