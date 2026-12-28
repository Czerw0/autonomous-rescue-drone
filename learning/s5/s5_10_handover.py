"""Stage 5: when does the old pilot, who lands better, take over from the fast network? No training here.

Run: uv run learning/s5/s5_10_handover.py
The fast network flies from the hospital to a point 6 m above a clearing. After the handover the old pilot holds the drone there for 8 s.
Three rules are compared in the same worlds: at once at the target, Karol's rule, and Karol's rule with a larger tilt.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import torch
from s5_02_train_weather import ROOT
from s5_06_wait_in_gusts import PILOT, load_pilot
from s5_08_fly_to_hills import FAST_LEAD_M, FAST_NETWORKS, FIRST_WORLD, WORLDS, prepare
from stable_baselines3 import PPO

from envs.glide_env import LEAD_M
from envs.point_env import DECISION_EVERY_S

FAST_NETWORK = f"{FAST_NETWORKS}_seed1"  # Karol's choice, the calmest one

# Karol's rule: slower than this, tilted less than this, and not farther from the target than this.
MAX_SPEED_M_S = 0.75
MAX_TILT_DEG = 10.0
MAX_DISTANCE_M = 15.0
RULES = {"at once": None, "Karol": MAX_TILT_DEG, "tilt 20": 20.0}  # the largest tilt, None = at the target without any condition

WAIT_S = 30.0  # the fast network gets this long at the target to fulfil the rule
HOLD_S = 8.0

RESULTS_DIR = ROOT / "results" / "s5_10_handover"


def may_take_over(env, goal_m, max_tilt_deg):
    return bool(np.linalg.norm(env.velocity_m_s()) < MAX_SPEED_M_S and env.tilt_deg() < max_tilt_deg
                and np.linalg.norm(goal_m - env.position_m()) <= MAX_DISTANCE_M)


def fly_and_hand_over(job):
    world, rule = job
    torch.set_num_threads(1)
    env, goal_m = prepare(world, "bad")
    fast, pilot = PPO.load(ROOT / "models" / f"{FAST_NETWORK}.zip", device="cpu"), load_pilot()
    env.lead_m = FAST_LEAD_M
    flight = {"world": world, "rule": rule, "wind_knots": round(env.weather[0], 1), "gust_knots": round(env.gust_knots, 1),
              "payload_kg": round(env.weather[2], 2)}
    if not env.start(goal_m):
        return {**flight, "result": "no way"}

    arrived_s, waiting_tilts_deg = None, []
    while True:
        action = fast.predict(env.observation(), deterministic=True)[0]
        if arrived_s is None:
            result = env.advance(action)
            if result == "arrived":
                arrived_s = env.data.time
            elif result is not None:
                return {**flight, "result": f"before the target: {result}"}
        else:
            waiting_tilts_deg.append(env.tilt_deg())
            if env.fly(action)[0]:
                return {**flight, "result": "crash while waiting for the rule"}
            if env.data.time - arrived_s > WAIT_S:
                return {**flight, "result": "rule never fulfilled", "median_waiting_tilt_deg": round(float(np.median(waiting_tilts_deg)), 1)}
        if (arrived_s is not None) if RULES[rule] is None else (not env.taking_off and env.data.time > 5.0 and may_take_over(env, goal_m, RULES[rule])):
            break

    flight |= {"handover_s": round(float(env.data.time), 2), "wait_s": round(float(env.data.time - arrived_s), 2) if arrived_s else 0.0,
               "speed_m_s": round(float(np.linalg.norm(env.velocity_m_s())), 2), "tilt_deg": round(env.tilt_deg(), 1),
               "distance_m": round(float(np.linalg.norm(goal_m - env.position_m())), 2)}
    env.lead_m = LEAD_M
    for _ in range(round(HOLD_S / DECISION_EVERY_S)):
        if env.fly(pilot.predict(env.observation(), deterministic=True)[0])[0]:
            return {**flight, "result": "crash after the handover"}
    return {**flight, "result": "held", "end_distance_m": round(float(np.linalg.norm(goal_m - env.position_m())), 2)}


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    jobs = [(FIRST_WORLD + number, rule) for rule in RULES for number in range(WORLDS)]
    print(f"{len(jobs)} flights", flush=True)
    with ProcessPoolExecutor(max_workers=14) as pool:
        flights = list(pool.map(fly_and_hand_over, jobs))
    for rule in RULES:
        rows = [flight for flight in flights if flight["rule"] == rule]
        results = [flight["result"] for flight in rows]
        waits_s = [flight["wait_s"] for flight in rows if "wait_s" in flight]
        print(f"{rule:8}", ", ".join(f"{results.count(result)} {result}" for result in sorted(set(results), key=results.count, reverse=True)),
              f"| wait median {np.median(waits_s):.1f} s, longest {max(waits_s):.1f} s")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"s5_10_handover_{datetime.now():%Y%m%d_%H%M%S}.json"
    result_path.write_text(json.dumps({"experiment": "s5_10_handover", "fast_network": FAST_NETWORK, "pilot": PILOT, "first_world": FIRST_WORLD,
                                       "max_speed_m_s": MAX_SPEED_M_S, "max_distance_m": MAX_DISTANCE_M, "rules_tilt_deg": RULES,
                                       "wait_s": WAIT_S, "hold_s": HOLD_S, "flights": flights}, indent=1), encoding="utf-8")
    print("Saved:", result_path)
