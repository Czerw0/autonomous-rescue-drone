"""Stage 5: from the roof of the hospital to a random clearing in the hills. The drone does not know the trees before the flight.

Run: uv run learning/s5/s5_08_fly_to_hills.py             the test: 100 worlds, in calm air and in bad weather
     uv run learning/s5/s5_08_fly_to_hills.py window 3    one flight in world 3 in the 3D window
     uv run learning/s5/s5_08_fly_to_hills.py window 3 4    the same, 4 times faster than real time
     uv run learning/s5/s5_08_fly_to_hills.py window 3 1 0  the same at normal speed, with fast network 0 of s5_09 (0, 1 or 2)
In the window: blue line = planned way, red cubes = trees found by the laser scanner, green ball = target.
The flight ends 6 m above the clearing. Landing there is the next step.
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
from stable_baselines3 import PPO

from envs.glide_env import LEAD_M
from envs.planner import COMFORT_M, CUBE_M, MARGIN_M, OCCUPIED, Map
from envs.point_env import DECISION_EVERY_S
from envs.weather import random_gusts, random_weather
from envs.world import HILLS_FULL_M, MEADOW, World
from envs.world_env import WorldEnv

FIRST_WORLD = 100  # worlds for building and tuning. The exam of the stage gets other ones.
WORLDS = 100
GOAL_ABOVE_GROUND_M = 6.0
GOAL_FROM_TREES_M = 6.0
MAX_GUST_KNOTS = 10.0  # bad weather: wind 0-20 knots, payload 0-1 kg, gusts up to +10 knots

FAST_NETWORKS = "s5_09_train_fast/s5_09_train_fast_20261228_170934"
FAST_LEAD_M = 2.0

RESULTS_DIR = ROOT / "results" / "s5_08_fly_to_hills"


def random_goal(world, rng):
    """A point above a clearing in the hills, away from the trees and the edge of the world."""
    rows, columns = np.where((world.zone == MEADOW) & (world.x_m > HILLS_FULL_M))
    while True:
        number = rng.integers(len(rows))
        x_m, y_m = world.x_m[columns[number]], world.y_m[rows[number]]
        inside = abs(x_m) < world.x_m[-1] - 8 and abs(y_m) < world.y_m[-1] - 8
        if inside and np.hypot(world.trees[:, 0] - x_m, world.trees[:, 1] - y_m).min() > GOAL_FROM_TREES_M:
            return np.array([x_m, y_m, world.ground_m(x_m, y_m) + GOAL_ABOVE_GROUND_M])


def prepare(seed, weather):
    world, rng = World(seed), np.random.default_rng(seed)
    env, goal_m = WorldEnv(world), random_goal(world, rng)
    wind, gusts, gust_knots = random_weather(rng), random_gusts(rng, 900.0), rng.uniform(0.0, MAX_GUST_KNOTS)
    if weather == "bad":
        env.set_gusts(*wind, gust_knots, gusts)
    return env, goal_m


def fly(env, pilot, goal_m, after_decision=lambda env: True):
    direct_m = float(np.linalg.norm(goal_m - env.world.start_m))
    result = None if env.start(goal_m) else "no way"
    flown_m, position_m, velocity_m_s, changes_m_s2 = 0.0, env.position_m(), env.velocity_m_s(), []
    while result is None and after_decision(env):
        action, _ = pilot.predict(env.observation(), deterministic=True)
        result = env.advance(action)
        flown_m += float(np.linalg.norm(env.position_m() - position_m))
        changes_m_s2.append(float(np.linalg.norm(env.velocity_m_s() - velocity_m_s)) / DECISION_EVERY_S)
        position_m, velocity_m_s = env.position_m(), env.velocity_m_s()
    return {"result": result or "stopped", "time_s": round(float(env.data.time), 1), "plans": env.plans,
            "direct_m": round(direct_m), "flown_m": round(flown_m), "mean_acceleration_m_s2": round(float(np.mean(changes_m_s2 or [0])), 2), "end_m": [round(float(number), 1) for number in position_m]}


def fly_world(job):
    seed, weather = job
    torch.set_num_threads(1)
    env, goal_m = prepare(seed, weather)
    knots, _, payload_kg = env.weather
    return {"world": seed, "weather": weather, "wind_knots": round(knots, 1), "gust_knots": round(env.gust_knots, 1),
            "payload_kg": round(payload_kg, 2), **fly(env, load_pilot(), goal_m)}


def run_test():
    jobs = [(FIRST_WORLD + number, weather) for weather in ("calm", "bad") for number in range(WORLDS)]
    print(f"{len(jobs)} flights", flush=True)
    flights = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for flight in pool.map(fly_world, jobs):
            flights.append(flight)
            if len(flights) % 20 == 0:
                print(f"{len(flights)} flights ready, {sum(one['result'] == 'arrived' for one in flights)} arrived", flush=True)
    print("weather  arrived     collisions  median time [s]  median speed [m/s]  acceleration [m/s2]  way / straight line  failures")
    for weather in ("calm", "bad"):
        rows = [flight for flight in flights if flight["weather"] == weather]
        good = [flight for flight in rows if flight["result"] == "arrived"]
        failures = [flight["result"] for flight in rows if flight["result"] != "arrived"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        middle = [np.median([numbers(flight) for flight in good]) for numbers in (
            lambda one: one["time_s"], lambda one: one["flown_m"] / one["time_s"], lambda one: one["mean_acceleration_m_s2"], lambda one: one["flown_m"] / one["direct_m"])]
        print(f"{weather:7}  {len(good):3} of {WORLDS}  {sum(reason.startswith('hit') for reason in failures):10}"
              f"  {middle[0]:15.0f}  {middle[1]:18.2f}  {middle[2]:19.2f}  {middle[3]:19.2f}  {reasons}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"s5_08_fly_to_hills_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps({"experiment": "s5_08_fly_to_hills", "pilot": PILOT, "margin_m": MARGIN_M, "comfort_m": COMFORT_M,
                                       "cube_m": CUBE_M, "lead_m": LEAD_M, "flights": flights}, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)


def show_flight(seed, speed, fast_network=None, weather="bad"):
    """fast_network=None: the pilot at its slow speed."""
    env, goal_m = prepare(seed, weather)
    network = load_pilot()
    if fast_network is not None:
        network, env.lead_m = PPO.load(ROOT / "models" / f"{FAST_NETWORKS}_seed{fast_network}.zip", device="cpu"), FAST_LEAD_M
    known = Map(env.world).cubes == OCCUPIED  # ground and buildings, only the new cubes are drawn
    print(f"World {seed}, wind {env.weather[0]:.0f} knots, gusts +{env.gust_knots:.0f}, payload {env.weather[2]:.1f} kg", flush=True)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 30.0, -25.0, 0.0
        clock = {"start_s": time.perf_counter(), "decisions": 0}

        def draw(scene):
            scene.ngeom = 0

            def add(kind, size, position_m, color):
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], type=kind, size=size, pos=position_m, mat=np.eye(3).flatten(), rgba=color)
                scene.ngeom += 1

            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.5, 0, 0], goal_m, [0.1, 0.9, 0.2, 0.8])
            points_m = env.route[env.reached:env.reached + 150]
            for from_m, to_m in zip(points_m[:-1], points_m[1:]):
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), [0.2, 0.5, 1.0, 0.8])
                mujoco.mjv_connector(scene.geoms[scene.ngeom - 1], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.06, from_m, to_m)
            found_m = env.map.corner_m + CUBE_M * (np.argwhere((env.map.cubes == OCCUPIED) & ~known) + 0.5)
            order = np.argsort(np.linalg.norm(found_m - env.position_m(), axis=1))[:400]
            for middle_m in found_m[order]:
                add(mujoco.mjtGeom.mjGEOM_BOX, [CUBE_M / 2] * 3, middle_m, [0.9, 0.2, 0.1, 0.25])

        def after_decision(env):
            clock["decisions"] += 1
            if clock["decisions"] % 10 == 0:
                with viewer.lock():
                    draw(viewer.user_scn)
            if clock["decisions"] % max(1, round(speed)) == 0:  # about 50 pictures per second at every speed
                viewer.cam.lookat[:] = env.position_m()  # MuJoCo's own tracking misses the drone when it carries a payload
                viewer.sync()
                ahead_s = env.data.time / speed - (time.perf_counter() - clock["start_s"])
                if ahead_s > 0:
                    time.sleep(ahead_s)
            return viewer.is_running()

        flight = fly(env, network, goal_m, after_decision)
        print(f"{flight['result']} after {flight['time_s']} s, {flight['flown_m']} m flown, {flight['plans']} plans", flush=True)
        while viewer.is_running() and flight["result"] != "stopped":
            time.sleep(0.1)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    if len(sys.argv) > 1 and sys.argv[1] == "window":
        show_flight(int(sys.argv[2]) if len(sys.argv) > 2 else 1, float(sys.argv[3]) if len(sys.argv) > 3 else 1.0,
                    int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        run_test()
