"""Stage 1 exam: predict 10 short flights from the motor settings alone.

Run the exam:      uv run experiments/s1_05_exam.py
Watch one flight:  uv run experiments/s1_05_exam.py --show 3   (after the exam)

A hit means all three answers are right: height, tilt direction, flight direction.
"""

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SEED = 1  # order of the flights
PASS_HITS = 8  # Karol's decision
FLIGHT_S = 2.0
START_HEIGHT_M = 5.0
HOVER_THRUST_N = 3.2495625  # per motor

# Smaller changes than these count as "no change".
MIN_HEIGHT_CHANGE_M = 0.05
MIN_DISTANCE_M = 0.05
MIN_TILT_DEG = 1.0

ROOT = Path(__file__).parent.parent
SCENE_PATH = ROOT / "assets" / "skydio_x2" / "scene.xml"
RESULTS_DIR = ROOT / "experiments" / "results"

# Change against hover in newtons: front left, front right, rear left, rear right.
SETTINGS_N = [
    (0.01, 0.01, -0.01, -0.01),
    (-0.01, 0.01, -0.01, 0.01),
    (0.11, 0.09, 0.11, 0.09),
    (0.05, 0.05, 0.05, 0.05),
    (-0.05, -0.05, -0.05, -0.05),
    (-0.02, 0.00, 0.00, 0.02),
    (0.10, 0.08, 0.12, 0.10),
    (-0.06, -0.06, -0.04, -0.04),
    (0.10, 0.10, 0.08, 0.08),
    (-0.02, 0.00, -0.02, 0.00),
]
random.Random(SEED).shuffle(SETTINGS_N)

HEIGHT_ANSWERS = {"u", "d", "s"}
DIRECTION_ANSWERS = {"n", "f", "b", "l", "r", "fl", "fr", "bl", "br"}


def new_flight(change_n):
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    data.qpos[2] = START_HEIGHT_M
    front_left, front_right, rear_left, rear_right = change_n
    # Motor order in the model file: rear right, rear left, front left, front right.
    data.ctrl[:] = HOVER_THRUST_N + np.array([rear_right, rear_left, front_left, front_right])
    mujoco.mj_forward(model, data)
    return model, data


def direction_name(forward, left, minimum):
    size = np.hypot(forward, left)
    if size < minimum:
        return "n"
    # A side counts only if it is a clear part of the movement (more than about 22 degrees off axis).
    name = ""
    if abs(forward) > 0.38 * size:
        name += "f" if forward > 0 else "b"
    if abs(left) > 0.38 * size:
        name += "l" if left > 0 else "r"
    return name


def fly(change_n):
    model, data = new_flight(change_n)
    while data.time < FLIGHT_S:
        mujoco.mj_step(model, data)

    height_change_m = data.qpos[2] - START_HEIGHT_M
    if abs(height_change_m) < MIN_HEIGHT_CHANGE_M:
        height = "s"
    else:
        height = "u" if height_change_m > 0 else "d"

    # Horizontal part of the drone's "up" axis: it points where the drone leans.
    xmat = data.body("x2").xmat
    tilt = direction_name(xmat[2], xmat[5], np.sin(np.radians(MIN_TILT_DEG)))
    flight = direction_name(data.qpos[0], data.qpos[1], MIN_DISTANCE_M)
    return {"height": height, "tilt": tilt, "flight": flight}


def print_setting(number, change_n):
    front_left, front_right, rear_left, rear_right = change_n
    print(f"\nFlight {number} of {len(SETTINGS_N)}, change against hover [N]:")
    print("              left    right")
    print(f"   front    {front_left:+.2f}    {front_right:+.2f}")
    print(f"   rear     {rear_left:+.2f}    {rear_right:+.2f}")


def ask(question, allowed):
    while True:
        answer = input(question).strip().lower()
        if answer in allowed:
            return answer
        print("   Allowed:", ", ".join(sorted(allowed)))


def run_exam():
    print(f"Each flight lasts {FLIGHT_S:.0f} s and starts level, without speed, at {START_HEIGHT_M:.0f} m.")
    print("Height at the end: u = up, d = down, s = same")
    print("Direction: f = front, b = back, l = left, r = right, n = none; diagonals: fl, fr, bl, br")

    answers = []
    for number, change_n in enumerate(SETTINGS_N, start=1):
        print_setting(number, change_n)
        answers.append({
            "height": ask("   height (u/d/s): ", HEIGHT_ANSWERS),
            "tilt": ask("   tilt direction: ", DIRECTION_ANSWERS),
            "flight": ask("   flight direction: ", DIRECTION_ANSWERS),
        })

    print("\nflight   your answer    simulation     result   (height / tilt / flight)")
    rows = []
    for number, (change_n, answer) in enumerate(zip(SETTINGS_N, answers), start=1):
        truth = fly(change_n)
        hit = answer == truth
        rows.append({"flight": number, "change_n": change_n, "answer": answer, "truth": truth, "hit": hit})
        print(f"{number:6}   {' / '.join(answer.values()):13}  {' / '.join(truth.values()):13}  {'hit' if hit else 'MISS'}")

    hits = sum(row["hit"] for row in rows)
    print(f"\nHits: {hits} of {len(rows)}. {'PASSED' if hits >= PASS_HITS else 'Not passed yet'} (needed: {PASS_HITS}).")

    RESULTS_DIR.mkdir(exist_ok=True)
    result_path = RESULTS_DIR / f"s1_05_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
    result = {"experiment": "s1_05_exam", "seed": SEED, "hits": hits, "pass_hits": PASS_HITS, "flights": rows}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved:", result_path)


def show_flight(number):
    print_setting(number, SETTINGS_N[number - 1])
    model, data = new_flight(SETTINGS_N[number - 1])
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # View from behind and above: front is up the screen, left is left.
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("x2").id
        viewer.cam.azimuth = 0
        viewer.cam.elevation = -25
        viewer.cam.distance = 4
        viewer.sync()
        time.sleep(2.0)
        wall_start_s = time.perf_counter()
        while viewer.is_running():
            # The picture freezes at the end of the flight; close the window to finish.
            if data.time < FLIGHT_S:
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.005, data.time - (time.perf_counter() - wall_start_s)))


parser = argparse.ArgumentParser()
parser.add_argument("--show", type=int, choices=range(1, len(SETTINGS_N) + 1), metavar="FLIGHT")
args = parser.parse_args()

if args.show:
    show_flight(args.show)
else:
    run_exam()
