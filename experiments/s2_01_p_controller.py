"""Stage 2, feedback: a P controller tries to hold the drone at the target height.

Run: uv run experiments/s2_01_p_controller.py
The drone flies for 10 s, then the height plot and the numbers are saved in experiments/results.
"""

from dbm import error
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer

KP_N_PER_M = 2.0  # total thrust correction for 1 m of error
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


def motor_thrust_n(height_m):
    """Return the thrust of ONE motor in newtons for the measured height."""
    
    error = TARGET_HEIGHT_M - height_m
    correction_n = KP_N_PER_M * error
    total_thrust_n = HOVER_THRUST_N * MOTORS + correction_n
    thrust_per_motor_n = total_thrust_n / MOTORS

    return thrust_per_motor_n

    # TODO(Karol): compute the error, then the correction, then the thrust of one motor.
    # Hint: KP_N_PER_M gives the correction for the whole drone, and HOVER_THRUST_N is for one motor.
    raise NotImplementedError("Write the P controller in motor_thrust_n first")


motor_thrust_n(START_HEIGHT_M)  # fail here, before the window opens, if the controller is not ready

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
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

        data.ctrl[:] = motor_thrust_n(height_m)  # feedback: measured height sets the thrust
        mujoco.mj_step(model, data)
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)

if len(times_s) < steps + 1:
    raise SystemExit("Window closed before the end of the flight, nothing saved.")

RESULTS_DIR.mkdir(exist_ok=True)
result_path = RESULTS_DIR / f"s2_01_p_controller_{datetime.now():%Y%m%d_%H%M%S}.json"
result = {
    "experiment": "s2_01_p_controller",
    "seed": None,  # nothing in this flight is random
    "kp_n_per_m": KP_N_PER_M,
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
plt.title(f"P controller, Kp = {KP_N_PER_M} N/m")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
