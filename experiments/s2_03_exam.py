"""Stage 2 exam: 100 random flights for P alone and for PD, on exactly the same flights.

Run: uv run experiments/s2_03_exam.py
There is no 3D window. The table is printed, the plot and the numbers are saved in experiments/results.
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

SEED = 2  # start and target heights
FLIGHTS = 100
FLIGHT_S = 15.0
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0  # range for both start and target

# Karol's definition of a successful flight, fixed before the exam.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

KP_N_PER_M = 2.0
KD_N_S_PER_M = {"P": 0.0, "PD": 3.0}
HOVER_THRUST_N = 3.2495625  # per motor
MOTORS = 4

ROOT = Path(__file__).parent.parent
SCENE_PATH = ROOT / "assets" / "skydio_x2" / "scene.xml"
RESULTS_DIR = ROOT / "experiments" / "results"


def is_success(times_s, heights_m, target_m):
    """Return True if the flight meets Karol's definition of success.

    times_s and heights_m are NumPy arrays with one value per simulation step.
    heights_m[0] is the start height.
    """
    time_limit = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - heights_m[0])
    gap_error = np.abs(target_m - heights_m)
    return np.all(gap_error[times_s >= time_limit] <= MAX_ERROR_M)


def check_is_success():
    """Four made-up flights from 4 m to 5 m, or back, with known answers. The limit is 3 s."""
    t = np.arange(0, FLIGHT_S, 0.01)
    cases = [
        ("reaches the target at 2.5 s and stays", np.where(t < 2.5, 4.0, 5.0), 5.0, True),
        ("reaches the target too late, at 3.5 s", np.where(t < 3.5, 4.0, 5.0), 5.0, False),
        ("leaves the target at 14 s", np.where((t < 2.5) | (t > 14), 4.0, 5.0), 5.0, False),
        ("flies down, on time", np.where(t < 2.5, 5.0, 4.0), 4.0, True),
    ]
    for name, heights_m, target_m, expected in cases:
        if bool(is_success(t, heights_m, target_m)) != expected:
            raise SystemExit(f"is_success is wrong for: {name}. Expected {expected}.")
    print("is_success passes the 4 checks.")


def fly(model, start_m, target_m, kd):
    data = mujoco.MjData(model)
    data.qpos[2] = start_m
    mujoco.mj_forward(model, data)
    times_s, heights_m = [], []
    for _ in range(round(FLIGHT_S / model.opt.timestep) + 1):
        times_s.append(data.time)
        heights_m.append(data.qpos[2])
        correction_n = KP_N_PER_M * (target_m - data.qpos[2]) - kd * data.qvel[2]
        data.ctrl[:] = HOVER_THRUST_N + correction_n / MOTORS
        mujoco.mj_step(model, data)
    return np.array(times_s), np.array(heights_m)


check_is_success()

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
rng = np.random.default_rng(SEED)
starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)

result = {
    "experiment": "s2_03_exam",
    "seed": SEED,
    "flights": FLIGHTS,
    "flight_s": FLIGHT_S,
    "max_error_m": MAX_ERROR_M,
    "base_time_s": BASE_TIME_S,
    "time_per_metre_s": TIME_PER_METRE_S,
    "kp_n_per_m": KP_N_PER_M,
    "controllers": {},
}
fig, axes = plt.subplots(1, len(KD_N_S_PER_M), figsize=(12, 4.5), sharey=True)

print("controller  successful flights")
for ax, (name, kd) in zip(axes, KD_N_S_PER_M.items()):
    rows = []
    for start_m, target_m in zip(starts_m, targets_m):
        times_s, heights_m = fly(model, start_m, target_m, kd)
        success = bool(is_success(times_s, heights_m, target_m))
        rows.append({
            "start_m": round(float(start_m), 3),
            "target_m": round(float(target_m), 3),
            "success": success,
            "final_error_m": round(float(target_m - heights_m[-1]), 4),
        })
        ax.plot(times_s, target_m - heights_m, color="tab:green" if success else "tab:red", alpha=0.3, linewidth=0.8)
    hits = sum(row["success"] for row in rows)
    result["controllers"][name] = {"kd_n_s_per_m": kd, "successes": hits, "rows": rows}
    print(f"{name:10}  {hits} of {FLIGHTS}")

    ax.axhspan(-MAX_ERROR_M, MAX_ERROR_M, color="gray", alpha=0.4)
    ax.set_title(f"{name}: {hits} of {FLIGHTS} (green = success)")
    ax.set_xlabel("time [s]")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("error [m]")
fig.tight_layout()

RESULTS_DIR.mkdir(exist_ok=True)
result_path = RESULTS_DIR / f"s2_03_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
fig.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
