"""Stage 4: take off and land again and again, each time on a steeper slope, then return to flat ground. No training here.

Run: uv run learning/s4/s4_09_hops_test.py
100 sequences of the pilot, then the 3D window shows a few of them. Close the window to finish.
In the window the whole ground changes its slope while the drone is high in the air. The green disc is the zone.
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
from s4_07_landing_test import why_failed, why_not_standing

from envs.hops_env import HopsEnv, random_hop
from envs.landing_env import ZONE_RADIUS_M
from live_preview import draw_route
from envs.route_env import SLIDE_S

PILOT_SEED = 1
VALIDATION_SEED = 90  # for comparing versions, not for an exam
SEQUENCES = 100
SLOPES_DEG = [5.0, 10.0, 15.0, 20.0, 0.0]  # of the landings; the first take-off is from flat ground
WINDOW_SEQUENCES = 2
PROCESSES = 5

RESULTS_DIR = ROOT / "results" / "s4_09_hops_test"


def draw_zone(viewer, zone_m, normal):
    turn, matrix = np.zeros(4), np.zeros(9)
    mujoco.mju_quatZ2Vec(turn, normal)
    mujoco.mju_quat2Mat(matrix, turn)
    zone = viewer.user_scn.geoms[viewer.user_scn.ngeom]  # the disc is only drawn
    mujoco.mjv_initGeom(zone, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ZONE_RADIUS_M, 0.003, 0],
                        pos=zone_m, mat=matrix, rgba=[0.1, 0.8, 0.2, 0.6])
    viewer.user_scn.ngeom += 1


def fly_hop(env, network, viewer):
    start_s, wall_start_s = env.data.time, time.perf_counter()
    crashed = landed = finished = False
    while not (crashed or landed or finished):
        action, _ = network.predict(env.observation(), deterministic=True)
        ground_waits = env.next_ground is not None
        crashed, landed, finished = env.advance(action)
        if viewer is not None:
            if not viewer.is_running():
                return {"result": "window closed"}
            if ground_waits and env.next_ground is None:
                draw_zone(viewer, env.route[-1], env.normal)
            viewer.sync()
            ahead_s = env.data.time - start_s - (time.perf_counter() - wall_start_s)
            if ahead_s > 0:
                time.sleep(ahead_s)
    time_s = round(float(env.data.time - start_s), 2)
    if env.taking_off:
        result = "failed take-off"
    elif landed:
        result = "landed" if env.stands_still() else why_not_standing(env)
    else:
        result = why_failed(env, crashed)
    return {"result": result, "time_s": time_s, "touch_speed_m_s": round(env.touch_speed_m_s, 3) if env.touched else None}


def fly_sequence(env, network, sequence, viewer=None):
    """The sequence ends with the first failure, as a real mission would."""
    rng = np.random.default_rng([VALIDATION_SEED, sequence])
    env.start_on_ground()
    hops = []
    for slope_deg in SLOPES_DEG:
        start_m = env.position_m()
        route, uphill_rad = random_hop(rng, env.ground_point_m, env.normal, slope_deg)
        # Start from the real place of the drone, a few centimetres from the middle of the last zone.
        env.start_hop(route, slope_deg, uphill_rad)
        if viewer is not None:
            draw_route(viewer, route, start_m)
        hops.append({"slope_deg": slope_deg, **fly_hop(env, network, viewer)})
        if viewer is not None:
            viewer.sync()
            print(f"   3D window: landing on {slope_deg:.0f} deg: {hops[-1]['result']}", flush=True)
            time.sleep(1.0)
        if hops[-1]["result"] != "landed":
            break
    return hops


def fly_sequences(numbers):
    torch.set_num_threads(1)
    env, network = HopsEnv(), load_network(PILOT_SEED)
    return [fly_sequence(env, network, number) for number in numbers]


def show_sequences():
    env, network = HopsEnv(), load_network(PILOT_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 5
        viewer.cam.elevation = -10
        for sequence in range(WINDOW_SEQUENCES):
            if viewer.is_running():
                fly_sequence(env, network, sequence, viewer)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"{SEQUENCES} sequences of {len(SLOPES_DEG)} take-offs and landings, network {PILOT_SEED}", flush=True)
    with ProcessPoolExecutor(max_workers=PROCESSES) as pool:
        parts = pool.map(fly_sequences, [range(first, SEQUENCES, PROCESSES) for first in range(PROCESSES)])
        sequences = [sequence for part in parts for sequence in part]

    print("hop  take-off from  landing on  tried  landed  median time [s]  failures")
    before_deg = 0.0
    for number, slope_deg in enumerate(SLOPES_DEG):
        hops = [sequence[number] for sequence in sequences if len(sequence) > number]
        good = [hop for hop in hops if hop["result"] == "landed"]
        failures = [hop["result"] for hop in hops if hop["result"] != "landed"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        median_s = np.median([hop["time_s"] for hop in good]) if good else np.nan
        print(f"{number + 1:3}  {before_deg:9.0f} deg  {slope_deg:6.0f} deg  {len(hops):5}  {len(good):6}  {median_s:15.1f}  {reasons}")
        before_deg = slope_deg
    complete = sum(len(sequence) == len(SLOPES_DEG) and sequence[-1]["result"] == "landed" for sequence in sequences)
    print(f"Complete sequences: {complete} of {SEQUENCES}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_09_hops_test", "validation_seed": VALIDATION_SEED, "networks": NETWORKS, "pilot_seed": PILOT_SEED,
              "slide_s": SLIDE_S, "slopes_deg": SLOPES_DEG, "complete": complete, "sequences": sequences}
    result_path = RESULTS_DIR / f"s4_09_hops_test_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path, flush=True)
    show_sequences()
