"""Stage 1, first contact with MuJoCo: a box falls onto flat ground.

Run: uv run experiments/s1_01_falling_box.py
Close the 3D window to finish.
"""

import time

import mujoco
import mujoco.viewer

MASS_KG = 1.3  # same as the Skydio X2
START_HEIGHT_M = 5.0
DT_S = 0.002
PRINT_EVERY_S = 0.1
PRINT_UNTIL_S = 1.5
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the fall

WORLD_XML = f"""
<mujoco>
  <option timestep="{DT_S}" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 10"/>
    <geom name="ground" type="plane" size="10 10 0.1" rgba="0.4 0.6 0.4 1"/>
    <body name="box" pos="0 0 {START_HEIGHT_M}">
      <freejoint/>
      <geom type="box" size="0.2 0.2 0.1" mass="{MASS_KG}" rgba="0.9 0.4 0.1 1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(WORLD_XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)  # computes positions for drawing, time does not move

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 12
    viewer.cam.lookat[:] = [0, 0, 2]
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  vertical speed [m/s]")
    steps_per_print = round(PRINT_EVERY_S / DT_S)
    step = 0
    wall_start_s = time.perf_counter()

    while viewer.is_running():
        if step % steps_per_print == 0 and data.time < PRINT_UNTIL_S:
            print(f"{data.time:8.1f}  {data.qpos[2]:10.2f}  {data.qvel[2]:20.2f}")

        mujoco.mj_step(model, data)
        step += 1
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)
