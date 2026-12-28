"""Stage 5: flying along a way with a target that glides in front of the drone, and practice of fast flight on random ways."""

import gymnasium as gym
import mujoco
import numpy as np
from scipy.ndimage import uniform_filter1d

from envs.point_env import DECISION_EVERY_S, SOFT_TILT_DEG
from envs.route_env import POINTS_SEEN, RouteEnv
from envs.weather import MAX_GUST_KNOTS, GustLandingEnv, gust_part, random_gusts, random_weather, set_weather

# The pilot sees 3 points that glide along the way in front of the drone, this far from each other. It used to get the points
# of the way one after another, and sped up and braked at each of them. A larger distance means a faster flight, but with 1.5 m
# and more it fell over in 1-2 of 24 flights in bad weather.
LEAD_M = 1.0

# Practice of fast flight.
LEADS_M = (1.0, 2.5)  # a new random distance for every flight, so the same network can fly slowly and fast
WAY_M = (30.0, 70.0)  # length of a way
WAY_STEP_M = 1.5
FLIGHT_S = 25.0
START_M = 200.0  # high above the ground, nothing can be hit here
MAX_OFF_WAY_M = 2.0  # farther from the way counts as a crash, because the planner leaves only 3 m to the obstacles
SMOOTH_WEIGHT = 0.01  # Karol's idea: a small price for every 1 m/s2 of acceleration, so an even speed pays
LANDING_REWARD = 20.0  # a small reward for a good landing, so the network does not crash into the ground to get more points
FAST_CRASH_REWARD = 10.0  
CRASH_REWARD = 20.0  # a large penalty for a crash, so the network does not fly into the ground to get more points
class GlideEnv(RouteEnv):
    lead_m = LEAD_M

    def __init__(self, **settings):
        self.along_m, self.done_m = np.arange(8.0), 0.0  # replaced by the first way, RouteEnv asks for an observation earlier
        super().__init__(**settings)

    def set_way(self, way_m):
        """A new way. It has to begin at the drone or just behind it."""
        self.route = way_m
        self.along_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way_m, axis=0), axis=1))])
        self.done_m = 0.0  # how far along the way the drone is
        self.follow_way()

    def on_way(self, places_m):
        """Points at the given distances from the start of the way. Behind its end the last point is repeated."""
        return np.column_stack([np.interp(places_m, self.along_m, self.route[:, axis]) for axis in range(3)])

    def follow_way(self):
        """Find the nearest place on the way, at most 1 m further than before and never back."""
        places_m = self.done_m + np.linspace(0.0, 1.0, 21)
        nearest = np.argmin(np.linalg.norm(self.on_way(places_m) - self.position_m(), axis=1))
        self.done_m = min(float(places_m[nearest]), float(self.along_m[-1]))
        self.reached = min(int(np.searchsorted(self.along_m, self.done_m, side="right")), len(self.route) - 1)  # next point
        self.target_m = self.route[self.reached].copy()

    def points_ahead_m(self):
        return self.on_way(self.done_m + self.lead_m * np.arange(1, POINTS_SEEN + 1)) - self.position_m()

    def fly(self, action):
        crashed = self.move(action)
        self.follow_way()
        return crashed, False


def random_way(rng):
    """A smooth line that starts at zero. Level pieces, climbs, and descents as steep as those of the planner."""
    length_m = rng.uniform(*WAY_M)
    heading_deg, headings, slopes = rng.uniform(-180, 180), [], []
    while len(headings) * WAY_STEP_M < length_m:
        kind = rng.random()
        slope_deg = rng.uniform(-10, 10) if kind < 0.45 else rng.uniform(-75, -20) if kind < 0.8 else rng.uniform(10, 50)
        heading_deg += rng.uniform(-70, 70)
        points = rng.integers(5, 14)
        headings += [heading_deg] * points
        slopes += [slope_deg] * points
    heading, slope = (np.radians(uniform_filter1d(np.array(angles, dtype=float), 6, mode="nearest")) for angles in (headings, slopes))
    steps_m = WAY_STEP_M * np.column_stack([np.cos(slope) * np.cos(heading), np.cos(slope) * np.sin(heading), np.sin(slope)])
    return np.vstack([np.zeros(3), np.cumsum(steps_m, axis=0)])


class FastEnv(GlideEnv):
    """One episode is one random way in random weather. The network does not get anything new to see."""

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)  # sets self.np_random, so the same seed gives the same flights
        rng = self.np_random
        return self.start_way(random_way(rng), rng.uniform(*LEADS_M), random_weather(rng), rng.uniform(0.0, MAX_GUST_KNOTS), random_gusts(rng)), {}

    def start_way(self, way_m, lead_m, weather, gust_knots, gusts):
        self.lead_m, self.weather, self.gust_knots, self.gusts = lead_m, weather, gust_knots, gusts
        set_weather(self, *weather)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = START_M
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(4)
        self.set_way(way_m + self.position_m())
        self.acceleration_m_s2 = 0.0
        return self.observation()

    def move(self, action):
        knots, direction_rad, payload_kg = self.weather
        set_weather(self, knots + self.gust_knots * gust_part(self.gusts, self.data.time), direction_rad, payload_kg)
        return super().move(action)

    def off_way_m(self):
        return float(np.linalg.norm(self.on_way([self.done_m])[0] - self.position_m()))

    def left_m(self):
        """The rest of the way and the distance back to it, so leaving the way costs points."""
        return float(self.along_m[-1] - self.done_m) + self.off_way_m()

    def reward(self, crashed):
        """rewards for routes and landing (progress, tilt above 45 degrees, crash) and his small price for uneven flight."""
        excess_deg = max(0.0, self.tilt_deg() - SOFT_TILT_DEG)
        soft_acc = max(0.0, self.acceleration_m_s2 - 1.0)  # a small penalty for every 1 m/s2 of acceleration, so an even speed pays
        speed_m_s = self.progress_m / DECISION_EVERY_S
        way_off = self.off_way_m()
        reward = self.progress_m 
        penalty = 0.1 * excess_deg / SOFT_TILT_DEG 
        if self.acceleration_m_s2 > 1.0:
            penalty += SMOOTH_WEIGHT * soft_acc
        if 4 < speed_m_s < 6:
            reward += 0.01
        if way_off > 1.0:
            penalty += 0.1 * way_off
        if crashed:
            penalty += CRASH_REWARD
        if crashed and speed_m_s > 6:
            penalty += FAST_CRASH_REWARD
        return float(reward-penalty)

    def step(self, action):
        left_before_m, velocity_m_s = self.left_m(), self.velocity_m_s()
        crashed, _ = self.fly(action)
        crashed = bool(crashed or self.off_way_m() > MAX_OFF_WAY_M)
        self.progress_m = left_before_m - self.left_m()
        self.acceleration_m_s2 = float(np.linalg.norm(self.velocity_m_s() - velocity_m_s)) / DECISION_EVERY_S
        return self.observation(), self.reward(crashed), crashed, bool(self.data.time >= FLIGHT_S), {}


class NewLandingEnv(GustLandingEnv):
    """The same flights with a landing in gusts as before, but with a new reward. Practised together with FastEnv."""

    def reward(self, crashed, landed):
        excess_deg = max(0.0, self.tilt_deg() - SOFT_TILT_DEG)
        speed_m_s = np.linalg.norm(self.velocity_m_s())
        soft_acc = max(0.0, self.acceleration_m_s2 - 1.0)  # a small penalty for every 1 m/s2 of acceleration, so an even speed pays

        reward = self.progress_m 
        penalty = 0.1 * excess_deg / SOFT_TILT_DEG 
        if self.height_above_ground_m() < 0.5:
            penalty += 0.1 * (0.5 - self.height_above_ground_m()) * speed_m_s
        if self.acceleration_m_s2 > 1.0:
            penalty += SMOOTH_WEIGHT * soft_acc
        if landed:
            reward += LANDING_REWARD 
        if crashed and speed_m_s > 6:
            penalty += FAST_CRASH_REWARD
        if crashed:
            penalty += CRASH_REWARD
        return float(reward-penalty)

    def advance(self, action):
        velocity_m_s = self.velocity_m_s()
        result = super().advance(action)
        self.acceleration_m_s2 = float(np.linalg.norm(self.velocity_m_s() - velocity_m_s)) / DECISION_EVERY_S
        return result
