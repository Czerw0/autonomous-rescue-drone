"""Progress messages and a live 3D window for trainings that run in other processes.

The training process saves a snapshot of its network every few thousand steps.
The main process loads the newest snapshot and keeps flying test flights with it in the 3D window.
"""

import os
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class Progress(BaseCallback):
    """Prints the progress of one training and saves snapshots for the 3D window."""

    def __init__(self, name, total_steps, report_every_steps, snapshot_path=None):
        super().__init__()
        self.name = name
        self.total_steps = total_steps
        self.report_every_steps = report_every_steps
        self.snapshot_path = snapshot_path
        self.next_report = 0

    def _on_training_start(self):
        self.start_steps = self.num_timesteps
        self.save_snapshot()

    def _on_step(self):
        steps = self.num_timesteps - self.start_steps
        if steps >= self.next_report and len(self.model.ep_info_buffer) > 0:
            mean_reward = np.mean([episode["r"] for episode in self.model.ep_info_buffer])
            print(f"{self.name:20} {steps:7} of {self.total_steps} steps, mean reward {mean_reward:7.1f}", flush=True)
            self.save_snapshot()
            self.next_report += self.report_every_steps
        return True

    def save_snapshot(self):
        if self.snapshot_path is None:
            return
        temporary_path = self.snapshot_path.with_name("writing_" + self.snapshot_path.name)
        self.model.save(temporary_path)
        try:
            os.replace(temporary_path, self.snapshot_path)  # the window never sees a half-written file
        except PermissionError:
            pass  # the window is reading the old snapshot right now, the next one will replace it


def draw_route(viewer, route, start_m=(0.0, 0.0, 5.0)):
    """Blue balls are checkpoints, the orange one is the final target, thin lines show the path. Nothing can be hit."""
    corners_m = np.vstack([start_m, route])  # most routes start 5 m above the middle of the world
    for i, point_m in enumerate(route):
        ball, line = viewer.user_scn.geoms[2 * i], viewer.user_scn.geoms[2 * i + 1]
        color = [1.0, 0.5, 0.0, 0.8] if i == len(route) - 1 else [0.2, 0.5, 1.0, 0.6]
        mujoco.mjv_initGeom(ball, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0],
                            pos=point_m, mat=np.eye(3).flatten(), rgba=color)
        mujoco.mjv_initGeom(line, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=np.zeros(3), pos=np.zeros(3),
                            mat=np.eye(3).flatten(), rgba=[0.2, 0.5, 1.0, 0.3])
        mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.015, corners_m[i], corners_m[i + 1])
    viewer.user_scn.ngeom = 2 * len(route)


def draw_wind(viewer, wind_m_s, from_m=(0.0, 0.0, 6.0)):
    """White arrow above the start: where the wind blows, longer = stronger. Call it after draw_route."""
    arrow = viewer.user_scn.geoms[viewer.user_scn.ngeom]
    mujoco.mjv_initGeom(arrow, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3),
                        mat=np.eye(3).flatten(), rgba=[1.0, 1.0, 1.0, 0.8])
    mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.05, np.array(from_m), np.array(from_m) + np.array(wind_m_s) / 5.0)
    viewer.user_scn.ngeom += 1


def fly_in_window(viewer, env, network, flight, flight_s):
    """Show one flight at normal speed. flight is (start_m, target_m, payload_kg)."""
    start_m, target_m, payload_kg = flight
    observation = env.start_flight(start_m, target_m, payload_kg)

    # Thin green disc at the target height. It is only drawn, the drone cannot hit it.
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0], type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.6, 0.005, 0],
        pos=[0, 0, target_m], mat=[1, 0, 0, 0, 1, 0, 0, 0, 1], rgba=[0.1, 0.8, 0.2, 0.35],
    )
    viewer.user_scn.ngeom = 1
    viewer.sync()

    wall_start_s = time.perf_counter()
    while env.data.time < flight_s and viewer.is_running():
        action, _ = network.predict(observation, deterministic=True)
        observation, _, _, _, _ = env.step(action)
        viewer.sync()
        ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)


def watch(env, snapshot_path, flights, flight_s, is_training):
    """Fly the test flights in turn with the newest network, as long as is_training() is True.

    flights is a list of (start_m, target_m, payload_kg). Closing the window stops only the preview.
    """
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 12
        viewer.cam.elevation = -5
        viewer.cam.lookat[:] = [0, 0, 5]
        flight_number = 0
        while viewer.is_running() and is_training():
            if not snapshot_path.exists():
                time.sleep(0.2)
                continue
            try:
                network = PPO.load(snapshot_path, device="cpu")
            except PermissionError:  # the training is replacing the file right now
                time.sleep(0.2)
                continue
            flight = flights[flight_number % len(flights)]
            flight_number += 1
            fly_in_window(viewer, env, network, flight, flight_s)
            _, target_m, payload_kg = flight
            print(f"   3D window: network after {network.num_timesteps} steps, payload {payload_kg} kg,"
                  f" height {env.data.qpos[2]:.2f} m, target {target_m} m", flush=True)
