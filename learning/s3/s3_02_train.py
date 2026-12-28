"""Stage 3, first training: PPO learns to reach and hold a height, with a live preview in 3D.

Run: uv run learning/s3/s3_02_train.py
Learning curve (in a second terminal): uv run tensorboard --logdir learning/runs
Training pauses every few thousand steps, and the drone shows the same test flight at normal speed.
Closing the 3D window stops only the preview, the training goes on.
"""

import json
import time
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import DECISION_EVERY_S, AltitudeEnv

SEED = 0  # start weights of the network, random flights and random attempts
STEPS_BETWEEN_PREVIEWS = 8192  # decisions of the network, 300 decisions are one flight
PREVIEWS_AFTER_TRAINING = 6
GAMMA = 0.99  # how much future rewards count

PREVIEW_START_M = 3.0
PREVIEW_TARGET_M = 6.0
PREVIEW_S = 6.0

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_02_train"
MODELS_DIR = ROOT / "models" / "s3_02_train"
RUNS_DIR = ROOT / "runs"  # TensorBoard logs, not in git
run_name = f"s3_02_train_{datetime.now():%Y%m%d_%H%M%S}"

model = PPO("MlpPolicy", AltitudeEnv(), seed=SEED, gamma=GAMMA, device="cpu", tensorboard_log=str(RUNS_DIR))
preview_env = AltitudeEnv()
preview_env.reset(seed=SEED)
previews = []


def preview(viewer, trained_steps):
    """Fly the test flight with the current network and show it at normal speed."""
    env = preview_env
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[2] = PREVIEW_START_M
    env.target_m = PREVIEW_TARGET_M
    mujoco.mj_forward(env.model, env.data)

    heights_m = [float(env.data.qpos[2])]
    wall_start_s = time.perf_counter()
    for _ in range(round(PREVIEW_S / DECISION_EVERY_S)):
        # deterministic: without the random attempts that are used in training
        action, _ = model.predict(env.observation(), deterministic=True)
        env.step(action)
        heights_m.append(float(env.data.qpos[2]))
        if viewer.is_running():
            viewer.sync()
            ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
            if ahead_s > 0:
                time.sleep(ahead_s)

    print(f"after {trained_steps:6} steps: height {heights_m[-1]:6.2f} m after {PREVIEW_S:.0f} s, target {PREVIEW_TARGET_M} m")
    previews.append({"trained_steps": trained_steps, "heights_m": [round(h, 3) for h in heights_m]})


with mujoco.viewer.launch_passive(preview_env.model, preview_env.data) as viewer:
    viewer.cam.distance = 12
    viewer.cam.elevation = -5
    viewer.cam.lookat[:] = [0, 0, 5]
    # Thin green disc at the target height. It is only drawn, the drone cannot hit it.
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.6, 0.005, 0],
        pos=[0, 0, PREVIEW_TARGET_M],
        mat=[1, 0, 0, 0, 1, 0, 0, 0, 1],
        rgba=[0.1, 0.8, 0.2, 0.35],
    )
    viewer.user_scn.ngeom = 1

    preview(viewer, 0)
    for _ in range(PREVIEWS_AFTER_TRAINING):
        model.learn(STEPS_BETWEEN_PREVIEWS, reset_num_timesteps=False, tb_log_name=run_name)
        mean_reward = np.mean([episode["r"] for episode in model.ep_info_buffer])
        print(f"mean reward of a training flight: {mean_reward:.0f}")
        preview(viewer, model.num_timesteps)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
model.save(MODELS_DIR / f"{run_name}.zip")
result = {
    "experiment": "s3_02_train",
    "seed": SEED,
    "gamma": GAMMA,
    "trained_steps": model.num_timesteps,
    "observation": "error, vertical speed",
    "reward": "-|error|",
    "preview_start_m": PREVIEW_START_M,
    "preview_target_m": PREVIEW_TARGET_M,
    "previews": previews,
}
(RESULTS_DIR / f"{run_name}.json").write_text(json.dumps(result), encoding="utf-8")

plt.figure(figsize=(9, 4.5))
colors = plt.cm.viridis(np.linspace(0, 0.95, len(previews)))
for flight, color in zip(previews, colors):
    times_s = np.arange(len(flight["heights_m"])) * DECISION_EVERY_S
    plt.plot(times_s, flight["heights_m"], color=color, label=f"{flight['trained_steps']} steps")
plt.axhline(PREVIEW_TARGET_M, color="green", linestyle="--", label="target")
plt.ylim(0, 12)
plt.xlabel("time [s]")
plt.ylabel("height [m]")
plt.title("The same flight before, during and after training")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f"{run_name}.png", dpi=120)
print("Saved:", MODELS_DIR / f"{run_name}.zip")
plt.show()
