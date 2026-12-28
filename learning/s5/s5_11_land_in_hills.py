"""Stage 5: the whole flight. From the roof of the hospital to the hills, and a landing on a place chosen by Karol's rule. No training.

Run: uv run learning/s5/s5_11_land_in_hills.py              the test: 100 worlds in bad weather
     uv run learning/s5/s5_11_land_in_hills.py window 3     one flight in world 3 in the 3D window, the green disc is the landing place
Two ways of flying: "two networks" (the fast one flies, the old pilot lands after Karol's handover rule) and "old pilot" (does everything).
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
from s5_02_train_weather import ROOT
from s5_06_wait_in_gusts import PILOT, load_pilot
from s5_08_fly_to_hills import FAST_LEAD_M, FIRST_WORLD, MAX_GUST_KNOTS, WORLDS
from s5_10_handover import FAST_NETWORK, MAX_DISTANCE_M, MAX_SPEED_M_S, MAX_TILT_DEG, WAIT_S, may_take_over
from stable_baselines3 import PPO

from envs.glide_env import LEAD_M
from envs.weather import random_gusts, random_weather
from envs.world import World
from envs.world_env import LANDING_FROM_CROWN_M, MAX_LANDING_SLOPE, WorldLandingEnv, landing_places

WAYS_OF_FLYING = ("two networks", "old pilot")
RESULTS_DIR = ROOT / "results" / "s5_11_land_in_hills"


def fly_and_land(seed, way_of_flying, after_decision=lambda env: True):
    torch.set_num_threads(1)
    world, rng = World(seed), np.random.default_rng(seed)
    places_m = landing_places(world)
    flight = {"world": seed, "way_of_flying": way_of_flying, "places": len(places_m)}
    if not len(places_m):
        return {**flight, "result": "no landing place in this world"}
    env, place_m = WorldLandingEnv(world), rng.choice(places_m)
    env.set_gusts(*random_weather(rng), rng.uniform(0.0, MAX_GUST_KNOTS), random_gusts(rng, 900.0))
    pilot = load_pilot()
    flyer = pilot
    if way_of_flying == "two networks":
        flyer, env.lead_m = PPO.load(ROOT / "models" / f"{FAST_NETWORK}.zip", device="cpu"), FAST_LEAD_M
    flight |= {"place_m": [round(float(number), 1) for number in place_m], "slope_deg": round(float(world.slope_deg[world.cell(*place_m[:2])]), 1),
               "wind_knots": round(env.weather[0], 1), "gust_knots": round(env.gust_knots, 1), "payload_kg": round(env.weather[2], 2)}

    result, arrived_s = None if env.start(place_m) else "no way", None
    while result is None and after_decision(env):
        if env.landing:
            result = env.land(pilot.predict(env.observation(), deterministic=True)[0])
            continue
        action = flyer.predict(env.observation(), deterministic=True)[0]
        if arrived_s is None:
            result = env.advance(action)
            if result == "arrived":
                result, arrived_s = None, float(env.data.time)
        elif env.fly(action)[0]:
            result = "crash before the handover"
        elif env.data.time - arrived_s > WAIT_S:
            result = "handover rule never fulfilled"
        if result is None and arrived_s is not None and may_take_over(env, env.goal_m, MAX_TILT_DEG):
            env.lead_m = LEAD_M
            env.start_landing()
    flight |= {"result": result or "stopped", "time_s": round(float(env.data.time), 1), "arrived_s": round(arrived_s, 1) if arrived_s else None}
    if env.touched:
        flight |= {"touch_speed_m_s": round(env.touch_speed_m_s, 2), "touch_tilt_deg": round(env.touch_tilt_deg, 1), "off_place_m": round(env.off_place_m(), 2)}
    return flight


def run_test():
    print(f"{len(WAYS_OF_FLYING) * WORLDS} flights", flush=True)
    with ProcessPoolExecutor(max_workers=14) as pool:
        jobs = [pool.submit(fly_and_land, FIRST_WORLD + number, way) for way in WAYS_OF_FLYING for number in range(WORLDS)]
        flights = [job.result() for job in jobs]
    for way in WAYS_OF_FLYING:
        rows = [flight for flight in flights if flight["way_of_flying"] == way]
        results = [flight["result"] for flight in rows]
        times_s = [flight["time_s"] for flight in rows if flight["result"] == "landed"]
        print(f"{way:12}  median time {np.median(times_s):.0f} s  ",
              ", ".join(f"{results.count(result)} {result}" for result in sorted(set(results), key=results.count, reverse=True)))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"s5_11_land_in_hills_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps({"experiment": "s5_11_land_in_hills", "fast_network": FAST_NETWORK, "pilot": PILOT, "first_world": FIRST_WORLD,
                                       "handover": [MAX_SPEED_M_S, MAX_TILT_DEG, MAX_DISTANCE_M], "max_slope": MAX_LANDING_SLOPE,
                                       "from_crown_m": LANDING_FROM_CROWN_M, "flights": flights}, indent=1), encoding="utf-8")
    print("Saved:", result_path)


def show_flight(seed):
    window = {"viewer": None, "decisions": 0}

    def after_decision(env):
        if window["viewer"] is None:
            window["viewer"] = mujoco.viewer.launch_passive(env.model, env.data)
            window["viewer"].cam.distance, window["viewer"].cam.elevation, window["viewer"].cam.azimuth = 14.0, -25.0, 0.0
            window["start_s"] = time.perf_counter()
        viewer = window["viewer"]
        if window["decisions"] % 10 == 0:
            with viewer.lock():
                scene = viewer.user_scn
                mujoco.mjv_initGeom(scene.geoms[0], type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.5, 0.05, 0], pos=env.place_m,
                                    mat=np.eye(3).flatten(), rgba=[0.1, 0.9, 0.2, 0.6])
                points_m = env.route[env.reached:env.reached + 100]
                for number, (from_m, to_m) in enumerate(zip(points_m[:-1], points_m[1:]), start=1):
                    mujoco.mjv_initGeom(scene.geoms[number], type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=np.zeros(3), pos=np.zeros(3),
                                        mat=np.eye(3).flatten(), rgba=[0.2, 0.5, 1.0, 0.8])
                    mujoco.mjv_connector(scene.geoms[number], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.04, from_m, to_m)
                scene.ngeom = max(1, len(points_m))
        window["decisions"] += 1
        viewer.cam.lookat[:] = env.position_m()
        viewer.sync()
        time.sleep(max(0.0, env.data.time - (time.perf_counter() - window["start_s"])))
        return viewer.is_running()

    print(fly_and_land(seed, "two networks", after_decision), flush=True)
    while window["viewer"] is not None and window["viewer"].is_running():
        window["viewer"].sync()
        time.sleep(0.05)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    if "window" in sys.argv:
        show_flight(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        run_test()
