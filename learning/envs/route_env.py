"""Stage 4 environment: the drone flies a smooth route of many points, like the output of a path planner."""

import gymnasium as gym
import numpy as np

from envs.point_env import BONUS_RADIUS_M, CRASH_REWARD, DECISION_EVERY_S, SOFT_TILT_DEG, START_HEIGHT_M, PointEnv

TARGETS = 8  # 7 checkpoints and the final target
# A smooth route, like the output of a path planner: short steps and gentle turns instead of random jumps.
MIN_STEP_M, MAX_STEP_M = 1.0, 2.0  # horizontal distance from one target to the next
MAX_TURN_DEG = 40.0  # change of direction at a checkpoint
MAX_CLIMB_M = 0.5  # change of height from one target to the next
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0

# Karol's rule: fly through a checkpoint, stop only at the final target. Checkpoints only show the way, so they need no
# precision. It was 0.20 in stage 4 and up to s5_03, where the drone sometimes hovered just outside it and waited.
CHECKPOINT_RADIUS_M = 0.30
FINAL_RADIUS_M = 0.05  # Karol's rule: stop this close to the final target
# After a checkpoint the visible points slide to the next ones in this time instead of jumping. 0 = jump.
# Longer is smoother, but slower. The exams s4_06 and s4_08 were flown with 0.2, changed to 0.6 after s4_09.
SLIDE_S = 0.6
SEE_LAST_ACTION = True  # True adds the last 4 motor settings to the observation, needed for a penalty for jerky motors
POINTS_SEEN = 3  # the current target and 2 more ahead (Karol's idea)
JERK_WEIGHT = 0.5  # penalty for changing the motor settings too much, chosen by Karol in s4_04
# The same time as in the test: 2 s + 1 s per metre of the route.
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0


def random_route(rng):
    point_m, route = np.array([0.0, 0.0, START_HEIGHT_M]), []
    direction_rad = rng.uniform(-np.pi, np.pi)  # the first target can be in any direction
    for _ in range(TARGETS):
        step_m = rng.uniform(MIN_STEP_M, MAX_STEP_M)
        climb_m = rng.uniform(-MAX_CLIMB_M, MAX_CLIMB_M)
        point_m = point_m + np.array([step_m * np.cos(direction_rad), step_m * np.sin(direction_rad), climb_m])
        point_m[2] = np.clip(point_m[2], MIN_HEIGHT_M, MAX_HEIGHT_M)
        route.append(point_m)
        direction_rad += np.radians(rng.uniform(-MAX_TURN_DEG, MAX_TURN_DEG))
    return np.array(route)


def closest_approach_m(from_m, to_m, target_m):
    """Smallest distance to the target on the way between two decisions. A fast drone could jump over a 10 cm zone."""
    way_m = to_m - from_m
    part = np.clip(np.dot(target_m - from_m, way_m) / max(np.dot(way_m, way_m), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(from_m + part * way_m - target_m))


class RouteEnv(PointEnv):
    """One episode is one route. The motors, the physics and the crash rules come from PointEnv."""

    def __init__(self, see_last_action=SEE_LAST_ACTION, jerk_weight=JERK_WEIGHT, **settings):
        self.jerk_weight = jerk_weight
        self.route = np.tile([0.0, 0.0, START_HEIGHT_M], (TARGETS, 1))
        self.reached = 0  # how many checkpoints are behind the drone
        self.limit_s = 0.0
        self.passed_at_s = 0.0  # when the drone flew through the last checkpoint
        self.progress_m = 0.0  # how much shorter the way to the end of the route got in this step, minus = flew back
        self.action_change = 0.0  # mean change of the 4 motor settings since the last decision, from 0 to 2
        super().__init__(see_last_action=see_last_action, **settings)

    def points_ahead_m(self):
        """Offsets to the current target and the next ones. After the last point the final target is repeated,
        so three equal offsets tell the network that this is where to stop."""
        numbers = np.minimum(self.reached + np.arange(POINTS_SEEN), len(self.route) - 1)
        points_m = self.route[numbers]
        since_checkpoint_s = self.data.time - self.passed_at_s + DECISION_EVERY_S
        if self.reached > 0 and since_checkpoint_s < SLIDE_S:
            before = np.minimum(self.reached - 1 + np.arange(POINTS_SEEN), len(self.route) - 1)
            part = since_checkpoint_s / SLIDE_S
            points_m = (1.0 - part) * self.route[before] + part * points_m
        return points_m - self.position_m()

    def way_left_m(self):
        """Distance to the current target plus the rest of the route after it."""
        rest = self.route[self.reached:]
        return float(np.linalg.norm(self.target_offset_m()) + np.linalg.norm(np.diff(rest, axis=0), axis=1).sum())

    def observation(self):
        # No world position: with it the networks got lost a few metres away from the start (s4_04).
        numbers = [self.points_ahead_m().flatten(), self.velocity_m_s(), self.rotation(), self.rotation_speed_rad_s()]
        if self.see_last_action:
            numbers.append(self.last_action)
        return np.concatenate(numbers).astype(np.float32)

    def reward(self, crashed, passed_checkpoint):
        if crashed:
            return CRASH_REWARD
        if self.reached == len(self.route) - 1 and np.linalg.norm(self.target_offset_m()) <= FINAL_RADIUS_M:
            return 0.1  # every step, so it pays to stay here
        excess_deg = max(0.0, self.tilt_deg() - SOFT_TILT_DEG)
        penalty = self.speed_weight * abs(self.velocity_m_s()[2]) + self.tilt_weight * excess_deg
        return float(self.progress_m - penalty / 100 - self.jerk_weight * self.action_change ** 2)

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)  # sets self.np_random, so the same seed gives the same routes
        return self.start_route(random_route(self.np_random)), {}

    def start_route(self, route):
        self.route, self.reached = route, 0
        points_m = np.vstack([[0.0, 0.0, START_HEIGHT_M], route])
        length_m = np.linalg.norm(np.diff(points_m, axis=0), axis=1).sum()
        self.limit_s = BASE_TIME_S + TIME_PER_METRE_S * float(length_m)
        return self.start_flight(route[0] - points_m[0])

    def fly(self, action):
        """Move by one decision and update the progress and the current target."""
        before_m, way_left_before_m = self.position_m(), self.way_left_m()
        action_before = self.last_action
        crashed = self.move(action)
        self.action_change = float(np.abs(self.last_action - action_before).mean())
        passed_checkpoint = bool(
            self.reached < len(self.route) - 1
            and closest_approach_m(before_m, self.position_m(), self.target_m) <= CHECKPOINT_RADIUS_M
        )
        if passed_checkpoint:
            self.reached += 1
            self.target_m = self.route[self.reached].copy()
            self.passed_at_s = self.data.time
        self.progress_m = way_left_before_m - self.way_left_m()
        return crashed, passed_checkpoint

    def step(self, action):
        crashed, passed_checkpoint = self.fly(action)
        truncated = bool(self.data.time >= self.limit_s)
        return self.observation(), self.reward(crashed, passed_checkpoint), crashed, truncated, {}
