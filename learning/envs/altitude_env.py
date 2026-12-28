"""Stage 3 environment: the drone learns to reach and hold a target height. It only flies up and down."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

FLIGHT_S = 15.0
DECISION_EVERY_S = 0.05  # the network sets the thrust 20 times per second, the physics runs at 100 Hz
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0  # range for both start and target, as in the stage 2 exam
CEILING_M = 12.0  # a flight above this height is cut off, otherwise a beginner flies away
HOVER_THRUST_N = 3.2495625  # per motor
MAX_THRUST_N = 13.0  # per motor, the limit of the X2 motors

SCENE_PATH = Path(__file__).parent.parent.parent / "assets" / "skydio_x2" / "scene.xml"


class AltitudeEnv(gym.Env):
    """One episode is one flight with a random start height and a random target height."""

    def __init__(self, speed_weight=0.0, max_payload_kg=0.0, see_last_action=False, full_thrust=False):
        self.speed_weight = speed_weight  # penalty for each 1 m/s of vertical speed, 0 means no penalty
        self.max_payload_kg = max_payload_kg  # a new random payload for every flight, the network is not told about it
        self.see_last_action = see_last_action
        self.full_thrust = full_thrust  # False: action 1 is twice the hover thrust (s3_02 to s3_05), True: full motor power
        self.last_action = 0.0  # from -1 to 1, 0 is the thrust that holds the empty drone
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.empty_mass_kg = float(self.model.body("x2").mass[0])
        self.target_m = 0.0
        self.physics_steps = round(DECISION_EVERY_S / self.model.opt.timestep)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        numbers = 3 if see_last_action else 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(numbers,), dtype=np.float32)

    def observation(self):
        height_m = self.data.qpos[2]
        vertical_speed_m_s = self.data.qvel[2]
        if self.see_last_action:
            return np.array([abs(height_m - self.target_m) if height_m < self.target_m else (self.target_m - height_m), vertical_speed_m_s, self.last_action], dtype=np.float32)
        return np.array([abs(height_m - self.target_m) if height_m < self.target_m else (self.target_m - height_m), vertical_speed_m_s], dtype=np.float32)

    def reward(self):
        height_m = self.data.qpos[2]
        vertical_speed_m_s = self.data.qvel[2]
        return float(-abs(height_m - self.target_m)- self.speed_weight * abs(vertical_speed_m_s))


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random, so the same seed gives the same flights
        start_m = self.np_random.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M)
        target_m = self.np_random.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M)
        payload_kg = self.np_random.uniform(0.0, self.max_payload_kg) if self.max_payload_kg > 0 else 0.0
        return self.start_flight(start_m, target_m, payload_kg), {}

    def start_flight(self, start_m, target_m, payload_kg=0.0):
        """Start a chosen flight. The exams use it to repeat exactly the same flights."""
        mujoco.mj_resetData(self.model, self.data)
        self.model.body("x2").mass[0] = self.empty_mass_kg + payload_kg
        self.data.qpos[2] = start_m
        self.target_m = target_m
        self.last_action = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def step(self, action):
        self.last_action = float(np.clip(action[0], -1.0, 1.0))
        extra_thrust_n = MAX_THRUST_N - HOVER_THRUST_N if self.full_thrust else HOVER_THRUST_N
        if self.last_action > 0:
            self.data.ctrl[:] = HOVER_THRUST_N + self.last_action * extra_thrust_n
        else:
            self.data.ctrl[:] = HOVER_THRUST_N * (1.0 + self.last_action)
        mujoco.mj_step(self.model, self.data, nstep=self.physics_steps)
        terminated = False
        truncated = bool(self.data.time >= FLIGHT_S - 1e-6 or self.data.qpos[2] > CEILING_M)
        return self.observation(), self.reward(), terminated, truncated, {}
