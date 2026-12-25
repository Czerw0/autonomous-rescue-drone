"""Stage 1, thrust: the Skydio X2 with the same constant thrust on all four motors.

Run: uv run experiments/s1_02_hover.py
Close the 3D window to finish.
"""

import time
from pathlib import Path

import mujoco
import mujoco.viewer

THRUST_PER_MOTOR_N = 3.2495625  
START_HEIGHT_M = 5.0
PRINT_EVERY_S = 0.5
PRINT_UNTIL_S = 5.0
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the flight

SCENE_PATH = Path(__file__).parent.parent / "assets" / "skydio_x2" / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)
data.qpos[2] = START_HEIGHT_M
data.ctrl[:] = THRUST_PER_MOTOR_N  # one value per motor, in newtons
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # The camera stands still, so that movement of the drone is visible.
    viewer.cam.distance = 8
    viewer.cam.elevation = -10
    viewer.cam.lookat[:] = [0, 0, 3.5]
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  vertical speed [m/s]")
    steps_per_print = round(PRINT_EVERY_S / model.opt.timestep)
    step = 0
    wall_start_s = time.perf_counter()

    while viewer.is_running():
        if step % steps_per_print == 0 and data.time < PRINT_UNTIL_S + model.opt.timestep / 2:
            print(f"{data.time:8.1f}  {data.qpos[2]:10.2f}  {data.qvel[2]:20.2f}")

        mujoco.mj_step(model, data)
        step += 1
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)
