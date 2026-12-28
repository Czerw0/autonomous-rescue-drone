"""Stage 4, exam of the flight to a point: 100 new flights that were never used for choosing a version.

Run: uv run learning/s4/s4_03_point_exam.py
All three networks fly exactly the same flights. No training and no 3D window here. Run it once: a network changed
after seeing this result needs another exam seed.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.point_env import PointEnv

NETWORKS = "s4_02_fly_to_point_20261226_174012"  # chosen on the validation flights (seed 40): 100, 98, 100
NETWORK_SEEDS = [0, 1, 2]

EXAM_SEED = 41
FLIGHTS = 100
MAX_TARGET_OFFSET_M = 2.0  # on each axis, the same as in training
PASS_MARK = 95

# Karol's definition of a successful flight, the same as in s4_02.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

TILT_LIMIT_DEG = 45.0  # Karol's wish, only counted here, it does not decide about success

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s4_03_point_exam"


def fly_exam(network_seed):
    torch.set_num_threads(1)
    network = PPO.load(ROOT / "models" / "s4_02_fly_to_point" / f"{NETWORKS}_seed{network_seed}.zip", device="cpu")
    env = PointEnv()
    offsets_m = np.random.default_rng(EXAM_SEED).uniform(-MAX_TARGET_OFFSET_M, MAX_TARGET_OFFSET_M, (FLIGHTS, 3))
    flights = []
    for offset_m in offsets_m:
        observation = env.start_flight(offset_m)
        times_s, errors_m, tilts_deg = [0.0], [float(np.linalg.norm(offset_m))], [0.0]
        crashed = finished = False
        while not (crashed or finished):
            action, _ = network.predict(observation, deterministic=True)
            observation, _, crashed, finished, _ = env.step(action)
            times_s.append(env.data.time)
            errors_m.append(float(np.linalg.norm(env.target_offset_m())))
            tilts_deg.append(env.tilt_deg())
        times_s, errors_m = np.array(times_s), np.array(errors_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * errors_m[0]
        outside = errors_m > MAX_ERROR_M
        flights.append({
            "offset_m": [round(float(x), 3) for x in offset_m],
            "success": bool(not crashed and np.all(errors_m[times_s >= limit_s] <= MAX_ERROR_M)),
            "crashed": crashed,
            # The last moment outside the 10 cm zone. It has no meaning for a crash.
            "time_to_target_s": None if crashed else round(float(times_s[outside][-1]) if outside.any() else 0.0, 2),
            "final_error_m": round(float(errors_m[-1]), 4),
            "max_tilt_deg": round(max(tilts_deg), 1),
        })
    return {"network_seed": network_seed, "flights": flights}


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    print(f"Exam: {FLIGHTS} new flights for each of {len(NETWORK_SEEDS)} networks", flush=True)
    with ProcessPoolExecutor(max_workers=len(NETWORK_SEEDS)) as pool:
        exams = list(pool.map(fly_exam, NETWORK_SEEDS))

    print("network  successful  crashes  median time to target [s]  median final distance [cm]  largest tilt [deg]  above 45 deg")
    for exam in exams:
        flights = exam["flights"]
        finished_flights = [flight for flight in flights if not flight["crashed"]]
        exam["successes"] = sum(flight["success"] for flight in flights)
        exam["crashes"] = len(flights) - len(finished_flights)
        exam["flights_above_tilt_limit"] = sum(flight["max_tilt_deg"] > TILT_LIMIT_DEG for flight in flights)
        time_s = np.median([flight["time_to_target_s"] for flight in finished_flights]) if finished_flights else np.nan
        error_cm = 100 * np.median([flight["final_error_m"] for flight in finished_flights]) if finished_flights else np.nan
        print(f"{exam['network_seed']:7}  {exam['successes']:3} of {FLIGHTS}  {exam['crashes']:7}  {time_s:25.2f}  {error_cm:26.1f}"
              f"  {max(flight['max_tilt_deg'] for flight in flights):18.0f}  {exam['flights_above_tilt_limit']:12}")
    passed = sum(exam["successes"] >= PASS_MARK for exam in exams)
    print(f"Pass mark {PASS_MARK} of {FLIGHTS}: reached by {passed} of {len(exams)} networks")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"experiment": "s4_03_point_exam", "exam_seed": EXAM_SEED, "networks": NETWORKS, "pass_mark": PASS_MARK,
              "max_target_offset_m": MAX_TARGET_OFFSET_M, "exams": exams}
    result_path = RESULTS_DIR / f"s4_03_point_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
