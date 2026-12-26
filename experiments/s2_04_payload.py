"""Stage 2, payload: the same PD controller, but the drone carries a mass the controller does not know about.

Run: uv run experiments/s2_04_payload.py
The drone flies for 10 s, then the height plot and the numbers are saved in experiments/results.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import random

KP_N_PER_M = 2.0  # total thrust correction for 1 m of error
KD_N_S_PER_M = 3.0  # total thrust correction for 1 m/s of vertical speed
PAYLOAD_KG = 0.5  # the controller is not told about it
TARGET_HEIGHT_M = 5.0
START_HEIGHT_M = 4.0
HOVER_THRUST_N = 3.2495625  # per motor
MOTORS = 4
FLIGHT_S = 10.0
PRINT_EVERY_S = 0.5
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the flight

ROOT = Path(__file__).parent.parent
SCENE_PATH = ROOT / "assets" / "skydio_x2" / "scene.xml"
RESULTS_DIR = ROOT / "experiments" / "results"


def motor_thrust_n(height_m, vertical_speed_m_s):
    """Return the thrust of ONE motor in newtons for the measured height and vertical speed (up is positive)."""
    error_m = TARGET_HEIGHT_M - height_m
    p_correction_n = KP_N_PER_M * error_m
    d_correction_n = KD_N_S_PER_M * (-vertical_speed_m_s)
    correction_n = p_correction_n + d_correction_n
    total_thrust_n = HOVER_THRUST_N * MOTORS + correction_n
    thrust_per_motor_n = total_thrust_n / MOTORS

    return thrust_per_motor_n


motor_thrust_n(START_HEIGHT_M, 0.0)  # fail here, before the window opens, if the controller is not ready

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
model.body("x2").mass[0] += PAYLOAD_KG
data = mujoco.MjData(model)
data.qpos[2] = START_HEIGHT_M
mujoco.mj_forward(model, data)

times_s, heights_m = [], []
steps = round(FLIGHT_S / model.opt.timestep)
steps_per_print = round(PRINT_EVERY_S / model.opt.timestep)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # The camera stands still, so that movement of the drone is visible.
    viewer.cam.distance = 6
    viewer.cam.elevation = -5
    viewer.cam.lookat[:] = [0, 0, TARGET_HEIGHT_M]
    # Thin green disc at the target height. It is only drawn, the drone cannot hit it.
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.6, 0.005, 0],
        pos=[0, 0, TARGET_HEIGHT_M],
        mat=[1, 0, 0, 0, 1, 0, 0, 0, 1],
        rgba=[0.1, 0.8, 0.2, 0.35],
    )
    viewer.user_scn.ngeom = 1
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  vertical speed [m/s]")
    wall_start_s = time.perf_counter()
    for step in range(steps + 1):
        if not viewer.is_running():
            break
        height_m = data.qpos[2]
        times_s.append(data.time)
        heights_m.append(height_m)
        if step % steps_per_print == 0:
            print(f"{data.time:8.1f}  {height_m:10.2f}  {data.qvel[2]:20.2f}")

        data.ctrl[:] = motor_thrust_n(height_m, data.qvel[2])  # feedback: height and speed set the thrust
        mujoco.mj_step(model, data)
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)

if len(times_s) < steps + 1:
    raise SystemExit("Window closed before the end of the flight, nothing saved.")

RESULTS_DIR.mkdir(exist_ok=True)
result_path = RESULTS_DIR / f"s2_04_payload_{datetime.now():%Y%m%d_%H%M%S}.json"
result = {
    "experiment": "s2_04_payload",
    "seed": None,  # nothing in this flight is random
    "payload_kg": PAYLOAD_KG,
    "kp_n_per_m": KP_N_PER_M,
    "kd_n_s_per_m": KD_N_S_PER_M,
    "start_height_m": START_HEIGHT_M,
    "target_height_m": TARGET_HEIGHT_M,
    "times_s": [round(t, 3) for t in times_s],
    "heights_m": [round(float(h), 4) for h in heights_m],
}
result_path.write_text(json.dumps(result), encoding="utf-8")

plt.figure(figsize=(9, 4.5))
plt.plot(times_s, heights_m, label="drone")
plt.axhline(TARGET_HEIGHT_M, color="green", linestyle="--", label="target")
plt.xlabel("time [s]")
plt.ylabel("height [m]")
plt.title(f"PD controller, payload {PAYLOAD_KG} kg, Kp = {KP_N_PER_M} N/m, Kd = {KD_N_S_PER_M} N·s/m")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
