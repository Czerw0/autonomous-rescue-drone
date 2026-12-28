"""Stage 4, exam of the routes: 100 new routes that were never used for choosing a version.

Run: uv run learning/s4/s4_06_route_exam.py
All three networks fly the same routes, then the 3D window shows a few of them. Close the window to finish.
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
from s4_05_train_route import INPUTS_WITH_LAST_ACTION, MODELS_DIR, ROOT, test_network
from stable_baselines3 import PPO

from live_preview import draw_route
from envs.route_env import CHECKPOINT_RADIUS_M, FINAL_RADIUS_M, SLIDE_S, TARGETS, RouteEnv, random_route

NETWORKS = "s4_05_train_route_20261226_184634"  # chosen on the validation routes (seed 60)
NETWORK_SEEDS = [0, 1, 2]
EXAM_SEED = 62
ROUTES = 100
PASS_MARK = 95
WINDOW_ROUTES = 5

RESULTS_DIR = ROOT / "results" / "s4_06_route_exam"


def load_network(network_seed):
    return PPO.load(MODELS_DIR / f"{NETWORKS}_seed{network_seed}.zip", device="cpu")


def fly_exam(network_seed):
    torch.set_num_threads(1)
    return {"network_seed": network_seed, **test_network(load_network(network_seed), EXAM_SEED, ROUTES)}


def show_routes(network_seed):
    network = load_network(network_seed)
    env = RouteEnv(see_last_action=network.observation_space.shape[0] == INPUTS_WITH_LAST_ACTION)
    rng = np.random.default_rng(EXAM_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 8
        viewer.cam.elevation = -20
        for _ in range(WINDOW_ROUTES):
            route = random_route(rng)
            observation = env.start_route(route)
            draw_route(viewer, route)
            crashed = finished = False
            wall_start_s = time.perf_counter()
            while not (crashed or finished) and viewer.is_running():
                action, _ = network.predict(observation, deterministic=True)
                observation, _, crashed, finished, _ = env.step(action)
                viewer.sync()
                ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
                if ahead_s > 0:
                    time.sleep(ahead_s)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"Exam: {ROUTES} new routes of {TARGETS} points for each of {len(NETWORK_SEEDS)} networks", flush=True)
    with ProcessPoolExecutor(max_workers=len(NETWORK_SEEDS)) as pool:
        exams = list(pool.map(fly_exam, NETWORK_SEEDS))

    print("network  full routes  crashes  median time [s]  speed at checkpoint [m/s]  motor jump  median max tilt [deg]  above 45 deg")
    for exam in exams:
        print(f"{exam['network_seed']:7}  {exam['successes']:4} of {ROUTES}  {exam['crashes']:7}  {exam['median_time_s'] or np.nan:15.1f}"
              f"  {exam['median_checkpoint_speed_m_s'] or np.nan:25.2f}  {exam['mean_motor_jump'] or np.nan:10.2f}"
              f"  {exam['median_max_tilt_deg']:21.0f}  {exam['routes_above_tilt_limit']:12}")
    passed = sum(exam["successes"] >= PASS_MARK for exam in exams)
    print(f"Pass mark {PASS_MARK} of {ROUTES}: reached by {passed} of {len(exams)} networks")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_06_route_exam", "exam_seed": EXAM_SEED, "networks": NETWORKS, "pass_mark": PASS_MARK,
              "targets": TARGETS, "checkpoint_radius_m": CHECKPOINT_RADIUS_M, "final_radius_m": FINAL_RADIUS_M,
              "slide_s": SLIDE_S, "exams": exams}
    result_path = RESULTS_DIR / f"s4_06_route_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)
    show_routes(max(exams, key=lambda exam: (exam["successes"], -(exam["median_time_s"] or 1e9)))["network_seed"])
