"""Stage 4: several targets in a row, flown by the networks that learned only single targets. No training here.

Run: uv run learning/s4/s4_04_route.py
First 100 random routes for each network, then the 3D window shows a few routes at normal speed.
Blue balls are checkpoints, the orange ball is the final target. Close the window to finish.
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
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from live_preview import draw_route
from envs.point_env import START_HEIGHT_M, PointEnv
from envs.route_env import CHECKPOINT_RADIUS_M, FINAL_RADIUS_M, MAX_CLIMB_M, MAX_STEP_M, MAX_TURN_DEG, MIN_STEP_M, TARGETS, closest_approach_m, random_route

NETWORKS = "s4_02_fly_to_point_20261226_174012"
NETWORK_SEEDS = [0, 1, 2]

# Karol's rule: stop at the final target. The radii of the checkpoints and the final target are in route_env.py.
FINAL_HOLD_S = 1.0  # how long the drone must stay in the final zone, proposed by Claude
# The time limit from stage 2, for the length of the whole route.
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

ROUTE_SEED = 50
ROUTES = 100
TILT_LIMIT_DEG = 45.0  # only counted, it does not decide about success

WINDOW_ROUTES = 5

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s4_04_route"


def make_routes():
    rng = np.random.default_rng(ROUTE_SEED)
    return [random_route(rng) for _ in range(ROUTES)]


def load_network(network_seed):
    return PPO.load(ROOT / "models" / "s4_02_fly_to_point" / f"{NETWORKS}_seed{network_seed}.zip", device="cpu")


def fly_route(env, network, route, viewer=None):
    env.start_flight(route[0] - np.array([0.0, 0.0, START_HEIGHT_M]))
    points_m = np.vstack([[0.0, 0.0, START_HEIGHT_M], route])
    length_m = float(np.linalg.norm(np.diff(points_m, axis=0), axis=1).sum())
    limit_s = BASE_TIME_S + TIME_PER_METRE_S * length_m
    reached, in_zone_since_s, max_tilt_deg, crashed = 0, None, 0.0, False
    wall_start_s = time.perf_counter()
    while env.data.time < limit_s and reached < TARGETS and not crashed:
        before_m = env.position_m()
        action, _ = network.predict(env.observation(), deterministic=True)
        _, _, crashed, _, _ = env.step(action)  # the 10 s end of a training flight is ignored, a route has its own limit
        max_tilt_deg = max(max_tilt_deg, env.tilt_deg())
        if reached < TARGETS - 1:
            if closest_approach_m(before_m, env.position_m(), env.target_m) <= CHECKPOINT_RADIUS_M:
                reached += 1
                env.target_m = route[reached].copy()  # the network sees the new target in its next decision
        elif np.linalg.norm(env.target_offset_m()) <= FINAL_RADIUS_M:
            in_zone_since_s = env.data.time if in_zone_since_s is None else in_zone_since_s
            if env.data.time - in_zone_since_s >= FINAL_HOLD_S - 1e-6:
                reached += 1
        else:
            in_zone_since_s = None
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
            if ahead_s > 0:
                time.sleep(ahead_s)
    return {
        "reached": reached,
        "success": reached == TARGETS and not crashed,
        "crashed": crashed,
        "time_s": round(float(env.data.time), 2),
        "limit_s": round(limit_s, 2),
        "length_m": round(length_m, 2),
        "max_tilt_deg": round(max_tilt_deg, 1),
        "end_position_m": [round(float(x), 2) for x in env.position_m()],
    }


def test_network(network_seed):
    torch.set_num_threads(1)
    env, network = PointEnv(), load_network(network_seed)
    return {"network_seed": network_seed, "routes": [fly_route(env, network, route) for route in make_routes()]}


def show_routes():
    env, network = PointEnv(), load_network(NETWORK_SEEDS[0])
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 8
        viewer.cam.elevation = -20
        for number, route in enumerate(make_routes()[:WINDOW_ROUTES], start=1):
            if not viewer.is_running():
                break
            draw_route(viewer, route)
            flight = fly_route(env, network, route, viewer)
            print(f"   3D window: route {number}, {flight['reached']} of {TARGETS} targets, {flight['time_s']:.1f} s"
                  f"{', CRASH' if flight['crashed'] else ''}", flush=True)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"{ROUTES} routes of {TARGETS} targets for each of {len(NETWORK_SEEDS)} networks", flush=True)
    with ProcessPoolExecutor(max_workers=len(NETWORK_SEEDS)) as pool:
        tests = list(pool.map(test_network, NETWORK_SEEDS))

    print("network  full routes  crashes  too slow  mean targets reached  median time [s]  largest tilt [deg]  above 45 deg")
    for test in tests:
        routes = test["routes"]
        test["successes"] = sum(route["success"] for route in routes)
        test["crashes"] = sum(route["crashed"] for route in routes)
        times_s = [route["time_s"] for route in routes if route["success"]]
        print(f"{test['network_seed']:7}  {test['successes']:4} of {ROUTES}  {test['crashes']:7}"
              f"  {ROUTES - test['successes'] - test['crashes']:8}  {np.mean([route['reached'] for route in routes]):20.2f}"
              f"  {np.median(times_s) if times_s else np.nan:15.1f}  {max(route['max_tilt_deg'] for route in routes):18.0f}"
              f"  {sum(route['max_tilt_deg'] > TILT_LIMIT_DEG for route in routes):12}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_04_route", "route_seed": ROUTE_SEED, "networks": NETWORKS, "targets": TARGETS,
              "step_m": [MIN_STEP_M, MAX_STEP_M], "max_turn_deg": MAX_TURN_DEG, "max_climb_m": MAX_CLIMB_M,
              "checkpoint_radius_m": CHECKPOINT_RADIUS_M, "final_radius_m": FINAL_RADIUS_M, "final_hold_s": FINAL_HOLD_S,
              "tests": tests}
    result_path = RESULTS_DIR / f"s4_04_route_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)
    show_routes()
