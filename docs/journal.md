# Project log

## Current state

- **Stage:** 4, flight to a point and landing
- **Status:** done, both criteria met, closed by Karol with `/end-session` 2026-12-26
- **Next step:** open stage 5, large world and weather, with `/start-stage 5`. First test the light drone with wind and a payload of about 1 kg, then keep it or choose a larger one (open decision in the plan).

### Stage 0 checklist

- [x] Repo created and cloned to the laptop
- [x] `CLAUDE.md`, plan and log added
- [x] `.claude/` folder unpacked into the repo folder (local only)
- [x] Git, uv, VS Code and the Claude Code extension checked
- [x] Project card in `README.md` approved by Karol (drafted by Claude at his request)
- [x] Empty uv project runs on the laptop
- [x] First commit and push

## Log

Newest entry first.

### 2026-12-26: Stage 4, routes and landing with one network

- One network controls all four motors, without a tilt controller (Karol's decision). The pilot is network 1 of `s4_05_train_route_20261226_184634`.
- Karol wrote the reward and decided the rules: success, checkpoint radius, 2 more points visible, good landing, legs, vertical approach. Claude wrote the environments, training, tests and the 3D window.
- Three numbers in a row are the three networks (seeds 0, 1, 2), each on 100 flights. All numbers are good flights out of 100.

| Experiment | Karol's prediction | Result |
|---|---|---|
| `s4_02_fly_to_point`, seed 40, several rewards | none recorded | best run 100, 98, 100 |
| `s4_03_point_exam`, seed 41 | none recorded | **100, 100, 100** |
| `s4_04_route`, seed 50, networks of `s4_02` | none recorded | 0 full routes; 100, 100, 100 when the network does not see its position in the world |
| `s4_05_train_route`, seed 60, from zero, reward for progress | none recorded | 74, 95, 89 with a 10 cm checkpoint radius, 100, 100, 100 with 20 cm |
| `s4_05_train_route`, 2 million more steps | longer training will fix the stopping | wrong: 50, 73, 79 |
| `s4_05_train_route`, penalty for jerky motors | none recorded | smoother, but 97, 94, 95 and 5 crashes, not used |
| `s4_06_route_exam`, seed 62 | none recorded | **100, 100, 100** |
| `s4_07_landing_test`, seed 80, flat, no landing training | none recorded | 1, 97, 97 |
| `s4_08_landing_exam`, seed 81, network 1 | none recorded | flat 99; slopes 98, but **invalid** (see below) |
| `s4_09_hops_test`, seed 90, 5 take-offs and landings in a row | none recorded | 73 full sequences, slopes invalid too |
| checks by Claude with legs and correct contact, seeds 85 and 90 (not saved in `results/`) | none recorded | flat 100, slopes 94, full sequences 87 |
| `s4_08_landing_exam`, seed 84, legs, propeller rule, vertical approach | none recorded | **flat 100, slopes of 5-20 degrees 98** |

- What works: the network lands without any landing training, because braking at a point on the ground is a soft landing. A calmer input (visible points slide for 0.6 s) calmed the flight without training.
- What does not: on slopes of about 20 degrees the touch is sometimes too fast. The drone still slows down at some checkpoints (Karol left it on purpose).
- Mistakes by Claude, corrected: the tilted ground was wrong in the physics twice (first not tilted at all, then touched 3-5 cm too late), so the first slope results were too good. Karol noticed that propellers went through the ground.
- Not checked: snow and mud, legs with a real mass, tilt above 45 degrees with the calmer flight, a comparison with a simple classical controller. The route exam was flown with a slide of 0.2 s and not repeated with 0.6 s, but every landing exam flight includes a route of 8 points.

### 2026-12-26: Stage 3, the network beats the PID

- Gymnasium, Stable-Baselines3 and TensorBoard added through uv (PyTorch for the processor, enough for a network this small).
- New folder `learning/` with the environment, scripts, results and saved networks. Described in `learning/README.md`. Trainings show progress in the terminal and a live 3D window (`live_preview.py`).
- Karol wrote the observation and the reward. Claude wrote the rest of the environment, the training and exam scripts and the preview.
- Karol's decisions: observation = error, vertical speed, last action; reward = −|error| − 0.2 · |speed|; full motor power for the network, as for the PID.

| Experiment | Karol's prediction | Result |
|---|---|---|
| `s3_02_train`, seed 0, exact mass | none recorded | reaches the target after 8,192 decisions, without overshoot after 16,384; later faster, but with an overshoot |
| `s3_03_exam`, seed 30, exact mass | none recorded | network 100 of 100 in 1.0 s, PD 100 of 100 in 3.5 s; largest overshoot of the network 0.86 m |
| `s3_04_speed_penalty`, 3 trainings per weight | none recorded | weight 0.2: overshoot 0.00-0.18 m; weight 5: the drone does not reach the target |
| `s3_05_payload`, seed 32, payload 0-1 kg | none recorded | 96, 70, 93 without the last action, 92, 94, 97 with it |
| `s3_06_full_thrust`, seed 32 | none recorded | 100, 100, 100 |
| `s3_07_final_exam`, seed 20, the flights of the stage 2 exam | none recorded | **networks 100, 100, 100, PID 96** |
| `s3_08_decision_step`, decision every 0.05 / 0.1 / 0.25 / 0.5 s | irregular flight with rare decisions | correct: 100, 74, 0, 0 of 100 |

- What works: the network is 2.5-3 times faster than the PID, also with an unknown payload.
- What does not: it leaves an error of almost 1 cm, while the PID leaves none, and it sometimes overshoots, by 0.8 m at most.
- Mistakes by Claude, corrected: the environment first allowed only half of the motor power, so heavy drones could not brake and hit the ground. The claim that a network without the third number must fail with a payload was wrong.
- Not proven: that the last action helps. The difference comes mostly from one weak training.
- Fine-tuning is prepared (`START_FROM` in `s3_06`), but not tested.

### 2026-12-26: Stage 2 done, PID controller and exam

- Karol wrote the P, D and I parts, the success rule in code and the tuning. Claude wrote the script skeletons, plots and the simulation around them.
- Success rule (Karol's decision, set before the exam): within 10 cm of the target at the latest 2 s + 1 s per metre after the start, until the end of the 15 s flight. His first version, 1.5 s per metre, failed all short flights, because it left no time for speeding up and braking.
- Matplotlib added through uv. Theory notes for stage 2 are in `docs/theory.md`.
- Order below: Kp / Ki / Kd. Single flights go from 4 m to 5 m and have no randomness, so no seed.

| Experiment | Karol's prediction | Result |
|---|---|---|
| `s2_01_p_controller`, 2 / 0 / 0 | rises slowly forever | wrong: swings around the target, 5.86 m down to 4.25 m, and only air drag calms it |
| `s2_01_p_controller`, motors off above 5 m (Karol's idea) | keeps swinging around 5 m | correct, but mostly below the target, on average at 4.59 m |
| `s2_02_pd_controller`, 2 / 0 / 1 | none recorded | overshoot to 5.32 m, within 10 cm from 5.8 s |
| `s2_02_pd_controller`, Kd = 10 | slower, too slow | correct: 4.87 m after 10 s |
| `s2_02_pd_controller`, Kd = 3 | none, chosen by trying | best: within 10 cm from 2.9 s, no real overshoot |
| `s2_03_exam`, seed 2, exact mass | PD passes all | P 3 of 100, PD 100 of 100 |
| `s2_04_payload`, PD, random unknown payload | falls | correct for 0.56 and 0.81 kg; with 0.21 kg and Kp = 10 it climbed, but stopped at 4.79 m |
| `s2_05_pid_controller`, payload 0.5 kg, 2 / 0.55 / 3 | none recorded | reaches the target, within 10 cm from 8.1 s (measured by Claude without the window) |
| `s2_05_pid_controller`, Karol's grid search on one flight | none recorded | 5.63 / 3.10 / 3.27, within 10 cm from 2.4 s (grid run again by Claude) |
| `s2_06_payload_validation`, seed 10, payload 0-1 kg | none recorded | the same gains pass only 29 of 100 |
| `s2_06_payload_validation`, I works only within 1 m of the target, 5 / 3 / 3.5 | none recorded | 27 of 100; without the zone 10 |
| `s2_06_payload_validation`, 30 / 18 / 12.325 | none recorded | 100 of 100 |
| `s2_07_final_exam`, seed 20, new flights | none recorded | **PID 96 of 100**, PD 3 of 100 |

- What works: PID holds the height with a payload it does not know.
- What does not: short flights down with a heavy payload. All 4 exam failures are of this kind, 0.03 to 0.15 s too late, because I first adds up in the wrong direction. The gains were not changed after the exam.
- Lesson: gains tuned on one flight did not carry over to other flights. Tuning, validation and exam flights are kept apart.
- `s2_06_payload_validation_20261226_120648.json` records wrong gains: both controllers really flew 30 / 3 / 2.35.
- The scripts keep only their latest version. Older variants (motors off above 5 m, the grid on 9 flights) are described here and in the notes, but are not in the code.

### 2026-12-25: Stage 1 done, world and physics

- MuJoCo 4.2 or newer added through uv. The Skydio X2 model from MuJoCo Menagerie is in `assets/skydio_x2/` (Apache 2.0, source commit in its README).
- Five scripts in `experiments/`, from a falling box to the exam. All of them run. Theory notes started in `docs/theory.md`.
- The physics has no randomness, so the flights need no seed. Only the exam uses one (seed 1, order of the flights).

| Experiment | Karol's prediction | Result |
|---|---|---|
| `s1_01_falling_box`, mass 1.3 kg against 13 kg | both fall equally fast | agrees with theory; only the 1.3 kg run is recorded |
| `s1_02_hover`, 3.188 N per motor | stays at 5 m | sank to 2.87 m in 5 s, because the plan gave 1.3 kg and the model weighs 1.325 kg |
| `s1_02_hover`, 3.2495625 N per motor | none recorded | Karol reported that it works; no numbers noted |
| `s1_03_tilt`, rear +0.01 N, front -0.01 N | tilts and flies forward, loses height | correct: 3.56 m after 3 s, tilt 56 degrees |
| `s1_03_tilt`, motors equal again after 1 s | keeps flying the same way, does not lose height | direction correct; height fell to 4.25 m, because the tilt kept growing |
| `s1_04_stop_rotation`, strength 2.0 | the opposite push must be stronger than the first | rotation stopped, then reversed |
| `s1_04_stop_rotation`, strength 1.0 | same hypothesis: equal is not enough | wrong: equal is enough to stop the rotation, but the tilt stays at 12.5 degrees (run by Claude) |
| `s1_05_exam`, seed 1 | 10 flights | 5 of 10, below the pass mark of 8 |

- Exam misses: 1, 2 and 10 came from predicting further ahead than 2 s, where the drone does fall. 4 (all motors weakened unequally) and 5 (diagonal) were real gaps. One new setting covering both gaps was fully right.
- Karol closed the stage on that basis. The exam itself was not repeated. Result: `experiments/results/s1_05_exam_20261225_220344.json`.
- Karol's decisions: pass mark 8 of 10; the time step topic moves to stage 3; the X2 stays for stages 1-4 and is reviewed before stage 5.

### 2026-12-25: Empty project runs, stage 0 closed

- Empty uv package created. `uv run autonomous-rescue-drone` prints its greeting and exits without errors. It has no dependencies yet.
- Checked versions: Git 2.56.1, uv 0.13.17, Python 3.12.16, VS Code 1.151.1, Claude Code extension 2.1.358.
- Karol's decision: `CLAUDE.md` and `.claude/` stay local. Both are in `.gitignore`, and the plan says so. They therefore have no backup on GitHub.
- No experiments in this stage.

### 2026-12-25: Project card approved and new repo name

- Repo and folder renamed to `autonomous-rescue-drone`.
- Progress log renamed to `docs/journal.md`, so that everything in the repo is in English.
- Claude drafted the project card in `README.md` from the decisions in the plan. Karol pointed out that evacuation must be part of the goal, so the card now covers both versions.
- Karol approved the card, the light and heavy drone split, and the order: version 1 first, then version 2.

### 2026-12-25: Claude Code structure

- Added `CLAUDE.md`. Prepared `.claude/` with settings, one Python rule and two skills: `/start-stage` and `/end-session`.
- Moved the plan (version 10) into the repo and translated it into English. From now on `docs/plan.md` is the main version.
