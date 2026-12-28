"""Stage 3, first check: does the environment work before any training?

Run: uv run learning/s3/s3_01_check_env.py
"""

import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import AltitudeEnv


env = AltitudeEnv()

# Made-up situations with known answers: (height, target, vertical speed, expected observation, expected reward).
cases = [
    (4.0, 5.0, 0.0, [1.0, 0.0], -1.0),
    (7.0, 5.0, 0.0, [-2.0, 0.0], -2.0),
    (5.0, 5.0, 1.5, [0.0, 1.5], 0.0),
]
env.reset(seed=0)
for height_m, target_m, speed_m_s, expected_observation, expected_reward in cases:
    env.data.qpos[2], env.data.qvel[2], env.target_m = height_m, speed_m_s, target_m
    observation, reward = env.observation(), env.reward()
    print(f"height {height_m} m, target {target_m} m, speed {speed_m_s} m/s -> observation {observation}, reward {reward}")
    if not np.allclose(observation, expected_observation):
        raise SystemExit(f"observation is wrong, expected {expected_observation}")
    if not np.isclose(reward, expected_reward):
        raise SystemExit(f"reward is wrong, expected {expected_reward}")

penalty_env = AltitudeEnv(speed_weight=0.2)
penalty_env.reset(seed=0)
penalty_env.target_m = 5.0
penalty_env.data.qpos[2] = 4.0
for speed_m_s in (1.5, -1.5):
    penalty_env.data.qvel[2] = speed_m_s
    reward = penalty_env.reward()
    print(f"height 4.0 m, target 5.0 m, speed {speed_m_s} m/s, weight 0.2 -> reward {reward:.2f}")
    if not np.isclose(reward, -1.3):
        raise SystemExit("the speed penalty is wrong, expected -1.3")

memory_env = AltitudeEnv(max_payload_kg=1.0, see_last_action=True)
memory_env.reset(seed=0)
memory_env.start_flight(4.0, 5.0)
memory_env.last_action = 0.7
observation = memory_env.observation()
print(f"height 4.0 m, target 5.0 m, speed 0.0 m/s, last action 0.7 -> observation {observation}")
if len(observation) != 3 or not np.allclose(observation, [1.0, 0.0, 0.7]):
    raise SystemExit("observation with the last action is wrong, expected [1.0, 0.0, 0.7]")
check_env(memory_env)

check_env(env)  # Stable-Baselines3 checks shapes and types
print("The environment is ready for training.")
