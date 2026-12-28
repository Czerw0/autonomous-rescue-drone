"""Stage 4 environment: the network controls all four motors and flies the drone to a point in the air."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

FLIGHT_S = 10.0
DECISION_EVERY_S = 0.02  # faster than in stage 3 (0.05), because a drone falls over faster than it falls down
START_HEIGHT_M = 5.0
HOVER_THRUST_N = 3.2495625  # per motor
MAX_THRUST_N = 13.0  # per motor, the limit of the X2 motors

# Each of these ends the flight as a crash.
MAX_TILT_DEG = 90.0
MIN_HEIGHT_M = 0.2
MAX_DISTANCE_M = 10.0  # from the target, otherwise a beginner flies away
BONUS_RADIUS_M = 0.05
CRASH_REWARD = -10.0  # chosen by Karol, must cost more than staying far from the target
SOFT_TILT_DEG = 45.0  # the tilt at which the penalty starts to increase

SCENE_PATH = Path(__file__).parent.parent.parent / "assets" / "skydio_x2" / "scene.xml"


class PointEnv(gym.Env):
    """One episode is one flight from a hover to a random point near the start."""

    def __init__(self, speed_weight=0.1, tilt_weight=0.5, max_target_offset_m=2.0, see_last_action=False):
        self.speed_weight = speed_weight  # penalty for each 1 m/s of vertical speed, 0 means no penalty
        self.tilt_weight = tilt_weight  # penalty for each degree of tilt, 0 means no penalty
        self.max_target_offset_m = max_target_offset_m  # largest offset on each axis, small first, larger later
        self.see_last_action = see_last_action
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.physics_steps = round(DECISION_EVERY_S / self.model.opt.timestep)
        self.target_m = np.zeros(3)
        self.last_action = np.zeros(4)  # from -1 to 1 for each motor, 0 is hover, 1 is full power, below -0.33 the motor stops

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        numbers = len(self.start_flight(np.zeros(3)))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(numbers,), dtype=np.float32)

    # What can be measured. Axes of the world: x, y, z (up). The drone starts with its front towards +x.

    def position_m(self):
        return self.data.qpos[:3].copy()

    def velocity_m_s(self):
        return self.data.qvel[:3].copy()

    def rotation(self):
        """9 numbers: where the front, left side and top of the drone point in the world."""
        return self.data.body("x2").xmat.copy()

    def rotation_speed_rad_s(self):
        """3 numbers: rotation around the front, left and up axis of the drone."""
        return self.data.qvel[3:6].copy()

    def tilt_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.rotation()[8], -1.0, 1.0))))

    def target_offset_m(self):
        """3 numbers: how far the target is along x, y and z. The sign gives the direction."""
        return self.target_m - self.position_m()

    def observation(self):
        numbers = [self.position_m(), self.target_offset_m(), self.velocity_m_s(), self.rotation(), self.rotation_speed_rad_s()]
        if self.see_last_action:
            numbers.append(self.last_action)
        return np.concatenate(numbers).astype(np.float32)

    def reward(self, crashed):
        if crashed:
            return CRASH_REWARD
        height_m = self.position_m()[2]
        vertical_speed_m_s = self.velocity_m_s()[2]
        excess_deg = max(0.0, self.tilt_deg() - SOFT_TILT_DEG)
        if np.linalg.norm(self.target_offset_m()) < BONUS_RADIUS_M:
            return float(1.0 - self.speed_weight * abs(vertical_speed_m_s))
        return float(float(-np.abs(self.target_offset_m()).sum() - self.speed_weight * abs(vertical_speed_m_s) - self.tilt_weight * abs(excess_deg))/100)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random, so the same seed gives the same flights
        offset_m = self.np_random.uniform(-self.max_target_offset_m, self.max_target_offset_m, 3)
        return self.start_flight(offset_m), {}

    def start_flight(self, target_offset_m):
        """Start a chosen flight. The exams use it to repeat exactly the same flights."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0.0, 0.0, START_HEIGHT_M]
        self.target_m = self.data.qpos[:3] + np.asarray(target_offset_m)
        self.last_action = np.zeros(4)
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def set_motors(self, action):
        self.last_action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        # One unit of action changes the thrust equally up and down. If "up" were stronger than "down", as in stage 3,
        # random attempts in training would lift the drone, and in a test without them it would hang too low.
        thrusts_n = HOVER_THRUST_N + self.last_action * (MAX_THRUST_N - HOVER_THRUST_N)
        self.data.ctrl[:] = np.clip(thrusts_n, 0.0, MAX_THRUST_N)

    def move(self, action):
        """Set the motors, move the physics by one decision and return True for a crash."""
        self.set_motors(action)
        mujoco.mj_step(self.model, self.data, nstep=self.physics_steps)
        mujoco.mj_kinematics(self.model, self.data)  # mj_step leaves the rotation matrix one step behind
        position_m = self.position_m()
        return bool(
            self.tilt_deg() > MAX_TILT_DEG
        )

    def step(self, action):
        crashed = self.move(action)
        truncated = bool(self.data.time >= FLIGHT_S - 1e-6)
        return self.observation(), self.reward(crashed), crashed, truncated, {}
