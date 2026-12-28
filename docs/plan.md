# Rescue Drone Simulation: project plan

## Goal (Karol's description, 2026-12-25)

The drone receives a call: an approximate location (an area of X by Z) and what is wrong with the person. It decides by itself what to take. It flies there, searches, and finds a place to land or works from a hover, depending on the terrain (for example trees). Then it either leaves the help or reports the position and returns, or it takes the person to hospital (point B) and returns to base (point A).

Effectiveness of the help comes first, speed second. The weights can be changed later.

## Mission flow

1. Call: area, description of the person's condition, weather.
2. Decision before take-off: equipment and strategy (delivery or evacuation).
3. Flight to the area.
4. Search.
5. Site assessment: landing, hover with a winch, or a drop nearby.
6. Help: delivery and position report, or transport to hospital.
7. Return to base.

The plan can change at any moment: low battery, bad weather, or a condition different from the one in the call.

## Starting scenarios (approved by Karol)

Simplified for the simulation, not medical advice. They do not have to match real procedures exactly (Karol's decision).

| Call | Equipment | Strategy |
|---|---|---|
| Lost, hypothermic, conscious | thermal blanket, radio, light | leave it, report the position, return |
| Severe bleeding | dressings, radio | deliver as fast as possible, then decide on evacuation |
| Leg injury, cannot walk | stretcher | evacuate to hospital |
| Unconscious | stretcher | evacuate or call rescuers |

## How we measure success

- Karol's decision: the weight of time depends on the case. For severe bleeding a faster drone is better, even if it reaches slightly fewer people.
- Karol's decision: there is no time limit. We measure how quickly help arrived. The mission reward comes only after completion, and it is larger the faster the help.
- An uncompleted mission (collision, empty battery, wrong help) gives 0. The battery naturally ends the mission.
- Proposed scoring: a fixed part for completion plus a bonus for speed. The bonus is larger for bleeding than for hypothermia. The weights are a setting that can be changed.
- The end-only reward applies to the whole mission. Learning to fly and land (stages 3-4) needs small rewards along the way, because otherwise the drone rarely reaches a success it could learn from.
- Main metric: percentage of missions completed with the right help.
- Second metric: time from call to help. It decides between versions of similar effectiveness. We look at the whole distribution of times, not only the mean.
- Safety: any collision with a person is a failed mission.
- With 100 missions, a result of about 80% has an uncertainty of roughly 8 percentage points each way, so important comparisons use more missions.

## Two versions of the project

- Version 1 (stages 0-8): light drone only. Search, delivery of help, position report. A finished portfolio project.
- Version 2 (stages 9-11): adds the heavy drone. Winch and stretcher, hospital, fully autonomous decision.

## Two drones (approved by Karol 2026-12-25)

| | Light | Heavy |
|---|---|---|
| Task | searches, delivers small equipment, reports the exact position | takes the person to hospital |
| Strength | fast take-off and flight | payload |
| When it flies | always first | when evacuation is needed |

The heavy drone does not need to search, because it flies to the position reported by the light one. The dispatcher decides whether to send it immediately or wait for confirmation.

## How we work (Karol's wishes)

- Plan and definition first, then build step by step.
- Understanding matters more than pace: what I am doing and why.
- Karol writes part of the code himself and vibe-codes part. The split: he vibe-codes the visuals, and he understands the decisions, data and evaluation.
- Blender: vibe coding through MCP (Karol's decision). We do not learn Blender from scratch; the basics come along the way.
- The drone's learning must be visible live, in 3D.
- The project should be as close as possible to real projects.
- Pace: no fixed hours or deadlines. The project grows slowly, like AI Training Coach.
- Theory comes only in the stage that needs it, not in advance (Karol's decision). Karol wants to learn RL and rewards:
  - Stage 3: the RL loop, observation, action, reward, policy, gamma, PPO in brief, reward hacking (exercise: the drone gets points only for getting closer to the target; how will it exploit that?).
  - Stage 4: sparse reward, small rewards along the way, learning from easy to hard.
  - Stage 6: exploration versus exploitation.
  - Stage 8: reward for the whole mission, completion versus speed.
  - Stage 10: decisions under uncertainty.

## Where we work (proposal)

- Project on claude.ai: plan, decisions, theory, discussing results.
- Claude Code in VS Code: code, tests, commits.
- The GitHub repo connects them: `docs/plan.md` (main version of the plan from stage 0), `docs/journal.md` (what is done and what is next). `CLAUDE.md` (rules) and `.claude/` stay local and are not in the repo.

## The cycle of every stage

1. Question and success criterion (a number).
2. Theory in a nutshell, only what is needed now.
3. The simplest version that works.
4. Experiment: we change one thing at a time. No predictions before the run any more (Karol's decision 2026-12-27).
5. Exam on 100 random trials the model has not seen.
6. Short note (what works, what does not, why) and a commit.

## Architecture: five separate parts

1. Flying: motor control and flight to a point.
2. Vision: camera and person detection.
3. Search: which way to fly to find the person quickly.
4. Mission: the order of actions (search, land, leave, return) and the reaction to a low battery.
5. Decision: what to take and which strategy to choose. First an explicit rule table, then a comparison with a method that learns.

We test each part separately, because otherwise we cannot tell what is breaking.

## World: large, generated, varied

Karol's decision: the places do not have to be real. A large world with varied cases matters more.

- A generator creates the world: you give it a number (seed) and settings, and you get terrain. The same number always gives the same world, so errors can be reproduced.
- Zones: meadow, forest, steep rocks, valley with a river, snow, buildings with the base and hospital.
- The size grows with the stages: 100 m (learning to fly), 1 km (terrain and search), 4 km (full missions).
- Training uses some world numbers, the exam uses others the drone has not seen.
- Real mountains (Patscherkofel, Nordkette) as an optional exam at the end.
- Measured 2026-12-25 on an ordinary CPU: a 4 x 4 km terrain with a 2 m grid computes as fast as a 200 m one. Trees slow it down: about 2400 times faster than real time without trees, about 300 times with 5 thousand trees, about 60 times with 20 thousand. Conclusion: trees with physics are placed only near the drone, the rest is a forest map.

## Hard cases (Karol's list)

First we test each one separately, then in combinations (for example fog and forest).

| Case | Generator setting | What it tests |
|---|---|---|
| Narrow valley | valley width | flying close to walls, turning back |
| Steep slope | gradient | whether landing is possible or a hover is needed |
| Dense forest | trees per hectare | visibility of the person, collisions, dropping between trees |
| Deep mud | ground type | recognising that flat does not mean safe to land on |
| Steep peak | ridge sharpness, height | precise hover, little space |
| Strong wind | strength and gusts | stability, battery use |
| Fog | visibility range | searching with a weak camera |

For later (Karol's decision: not now, but write it down): ski-lift cables and power lines; a wrong call (the person is outside the given area).

## How learning is shown

- Live 3D window: every few thousand steps training pauses and the drone shows a flight at normal speed.
- Recordings from successive moments of learning side by side: before, during, after.
- Live progress chart (TensorBoard).

## Two 3D worlds from the same terrain

- MuJoCo: physics and training. Fast, simpler look.
- Blender: realistic images for learning vision. Slow, good-looking.

How we connect them (Karol wants a good-looking Blender version linked to the simulation):

1. Models from Blender to MuJoCo: drone, trees, person, base, hospital. The live window looks better, while simple shapes handle collisions.
2. Flight from MuJoCo to Blender: we save the drone's position and rotation at every moment and replay them in Blender as a film.
3. Images from Blender to YOLO: learning vision (stage 7).

Physics and training stay in MuJoCo. Blender does not run in the training loop, because rendering is too slow.

Rules for working with Blender through MCP:

- The result is a script in the repo that creates the scene from scratch, not only a saved scene. This lets us generate many variants.
- Save the file before every larger change, because the AI runs real code in Blender.
- Karol decides what we randomise (light, weather, clothing, the person's pose, camera height) and checks the labels himself.

## Stages

### 0. Definition and setup

- We do: project card (goal, scope, what we are NOT doing, success metrics), repository, environment.
- You learn: how to narrow a problem, repo structure, uv, git.
- Done when: the card is approved and an empty project runs on the laptop.

### 1. World and physics

- We do: a 3D drone in MuJoCo, manual motor control, first flights and crashes.
- You learn: thrust, gravity, tilt; the difference between the world model and its state.
- Yourself: experiments with thrust and tilt. AI: window and drawing.
- Done when: you can predict what the drone will do after a change in thrust or tilt. Test: 10 motor settings not tried before; a hit means all three are right (up or down, tilt direction, flight direction). Pass: 8 out of 10 (Karol's decision 2026-12-25).

### 2. A pilot without AI, and an exam

- We do: a simple PID controller that holds altitude, and a 100-flight test.
- You learn: feedback, baseline, success metric.
- Yourself: the controller and the definition of a successful flight. AI: plots.
- Successful flight (Karol's decision 2026-12-25): at the latest 2 s + 1 s per metre of distance after the start, the drone is within 10 cm of the target height and stays there until the end of the 15 s flight. The AI in stage 3 gets the same rule.
- Done when: the PID has a numerical score to compare the AI with.
- Result (2026-12-26): PID 96 of 100 on new flights (`s2_07_final_exam`, seed 20), start and target 2-8 m, unknown payload 0-1 kg. PD: 3 of 100. The AI is compared with this score under the same conditions.

### 3. First live learning

- We do: the drone learns to hold altitude, and the 3D window regularly shows its progress.
- You learn: the simulation time step (moved from stage 1, Karol's decision 2026-12-25), observation, action, reward, policy, PPO, learning curve, training randomness, reward hacking.
- Yourself: observation and reward. AI: live preview.
- Done when: the error is below 10 cm in 95 out of 100 flights and you can compare the result with the PID.
- Result (2026-12-26): three networks trained from different seeds each pass 100 of 100 flights of the stage 2 exam (`s3_07_final_exam`, seed 20, unknown payload 0-1 kg), PID 96. Observation: error, vertical speed, last action. Reward: −|error| − 0.2 · |speed|. Full motor power, a decision every 0.05 s.

### 4. Flight to a point and landing

- We do: 3D movement, flight to a target, landing on flat ground, then on a slope.
- You learn: learning from easy to hard, control layers, reward design.
- The network controls the four motors directly, without a tilt controller below it (Karol's decision 2026-12-26). First flight to a point in the air, then landing.
- Reaching the target (Karol's decision 2026-12-26): the rule from stage 2 in 3D. At the latest 2 s + 1 s per metre of distance after the start, the drone is within 10 cm of the target and stays there until the end of the 10 s flight.
- Result of the first part (2026-12-26): three networks each pass 100 of 100 new flights to a point up to 2 m away on each axis (`s4_03_point_exam`, seed 41).
- Several targets (Karol's decision 2026-12-26): the drone flies through a checkpoint without stopping and stops at the final target (within 5 cm). The light drone may turn at full speed, the heavy transport drone in stage 9 may not.
- On a route the network sees the current target and 2 more points ahead (Karol's decision 2026-12-26), and no longer its position in the world: with it the drone got lost about 8 m from the start.
- Result of the routes (2026-12-26): three networks each fly 100 of 100 new smooth routes of 8 points (`s4_06_route_exam`, seed 62). The radius of a checkpoint is 20 cm (changed by Karol from 10 cm), and the visible points slide to the next ones in 0.2 s.
- Landing (Karol's decision 2026-12-26): it continues the route. The drone flies through the 8 points and then lands in a zone. The training continues the route networks.
- Good landing on flat ground (Karol's decision 2026-12-26): at the first touch at most 0.5 m/s, at most 15 degrees of tilt and at most 15 cm from the middle of the zone, then the drone stands there for 2 s without bouncing off. Anything worse counts as a crash.
- Result of the landing exam (2026-12-26, `s4_08_landing_exam`, seed 81): the pilot, network 1 of `s4_05_train_route_20261226_184634`, makes 99 of 100 good landings on flat ground without landing training. The 98 of 100 on slopes is invalid (see below), so the exam was repeated (next results below). Still open: tilt above 45 degrees on some routes, wet or snowy ground.
- Extra test (Karol's idea 2026-12-26): take-off and landing several times in a row, each time on a steeper slope (`s4_09_hops_test`, seed 90): 73 of 100 full sequences of 5 hops. With a slide of the visible points of 0.6 s instead of 0.2 s: 97 of 100 and a calmer flight, so 0.6 s is used from now on. Karol noticed that the propellers hit the slope. His decision: the drone gets legs, and a propeller on the ground means a failed landing. All slope results before the legs are invalid (late contact with the tilted ground, see `docs/theory.md`). With legs and correct contact: 100 of 100 flat, 93 of 100 on slopes, 77 of 100 sequences (tests, not an exam). Rough terrain with obstacles stays in stage 5.
- Vertical approach (Karol's decision 2026-12-26): the last checkpoint is at most 10 cm to the side of the zone. Tests: 100 of 100 flat, 94 of 100 on slopes, 87 of 100 sequences. Weak spot: slopes of about 20 degrees, where the touch is sometimes too fast.
- Result of the second landing exam (2026-12-26, seed 84, with legs and the propeller rule): 100 of 100 on flat ground, 98 of 100 on slopes of 5-20 degrees. The legs go from the middle of the body to four sides (Karol's decision).
- Order agreed with Karol 2026-12-26: several targets in a row, then landing on flat ground, then on a slope. Path planning around obstacles comes in stage 5. Karol wants the tilt to stay below 45 degrees; about a third of the flights exceed it now, to be solved with landing.
- Done when: it reaches the target in 95 out of 100 trials and lands without tipping over in 90 out of 100.

### 5. Large world and weather

- We do: a world generator with zones, a distance sensor, wind. Option: real Tyrolean terrain from elevation data.
- You learn: generating terrain from noise, collisions, noisy sensors, randomising conditions (domain randomization), splitting worlds into training and test sets.
- Yourself: generator rules (where the forest is, where the rocks are). AI: textures and look.
- First test (2026-12-27, `s5_01_wind_payload`, seed 100): the pilot of stage 4 lands 100 of 100 times in calm air, 42 in a steady wind of 8 m/s (16 knots), 0 with a payload of 1 kg. The motors are strong enough in a hover, the network was never trained for this.
- New observation (Karol's decision 2026-12-27): the network also sees its last 4 motor settings. It is compared with the same training without them.
- First training in weather (2026-12-27, `s5_02_train_weather`): the best network makes 88 of 100 landings in random weather (pilot 46), but the landings got worse during every training, because the practice routes had no landing. Karol's decision: the network practises real landings with its own reward.
- Training with real landings (2026-12-27, `s5_03_train_landing`, seed 104): no gain, the best network is still `s5_02_train_weather_20261227_150148_A_seed2`, 90 of 100 in random weather and 100 in calm air. Karol's decision: version A stays, so the network sees its last 4 motor settings.
- The radius of a checkpoint is 30 cm instead of 20 cm (Karol's decision 2026-12-27): the points in the air only show the way, precision matters above the landing place. A planned path must keep this margin from obstacles.
- Wind is given in knots, 1 knot = 0.514 m/s (Karol's decision 2026-12-27). It has a base and gusts on top of it: usually +5 knots, up to +20 in some scenarios.
- Gusts (accepted by Karol 2026-12-27): a break of 3-8 s, a length of 1-3 s, a rise of 0.5 s, the direction of the base wind. First test without training (`s5_04_gusts`, seed 108): 180 of 200 landings without gusts, 157 with +20 knots. After training in gusts with the same reward (`s5_05_train_gusts_20261227_185023`, network 0, seed 109): 197 of 200 without gusts, 188 with +10, 169 with +20 knots, 200 in calm air. Landing in a strong gust stays the weak spot.
- The pilot since 2026-12-27: network 0 of `s5_05_train_gusts_20261227_185023`. Karol's rule: no landing in a gust and 0.5 s after it, the drone waits 1 m above the zone. It is a rule and not a reward. Result (`s5_06_wait_in_gusts`, seed 113): with +20 knots 189 of 200 landings instead of 168, about 0.4 s longer.
- Karol's decision (2026-12-27): the world has a town and flat ground. The drone starts from the roof of the hospital in the town and flies to the hills. The hospital stands in another place in every world. So the base (point A) and the hospital (point B) are the same place, unless Karol decides otherwise.
- First world (2026-12-27, `learning/envs/world.py`): 400 x 200 m from a seed: a flat town with 15 buildings, flat meadows, then hills with forest, rocks and clearings. Rules proposed by Claude, accepted by Karol: rock above 35 degrees, clearings below 15 degrees, no trees on the highest 10%, 100 trees per hectare of forest. A river and swamps were added on Karol's request, the drone must not land on them. Snow and a larger world come later.
- Avoiding obstacles (Karol's decision 2026-12-27: like a real drone): the drone knows the ground and the buildings, finds the trees with a laser scanner, and a planner (A* on a 3D grid, margin 3 m) chooses the points for the network. Result (`s5_08_fly_to_hills`, worlds 100-199): 100 of 100 arrived in calm air and 100 of 100 in bad weather, no collision. With the scanner off 19 of 40. Still open: landing on the terrain, noise of the scanner, speed (1.4 m/s).
- Fast and smooth flight (2026-12-28): the pilot follows a target that glides along the way in front of it. With 1 m the flight is even, but only 1.7 m/s (100 of 100 arrived in bad weather). Karol's decision: train the pilot at a higher speed (`s5_09_train_fast`), half of the practice are fast ways, half landings in gusts, so landing is not forgotten.
- Rewards by Karol (`learning/envs/glide_env.py`): progress along the way, minus tilt above 45 degrees and acceleration above 1 m/s2, a small bonus at 4-6 m/s on fast ways, +20 for a landing, -20 for a crash and -10 more above 6 m/s.
- Success of this training, accepted by Karol before it: at most 5% crashes on fast ways (pilot 22 of 60 at 3.9 m/s), at least 185 of 200 landings with gusts of +20 knots (pilot 189), at least 95 of 100 flights to the hills in bad weather with at least 3 m/s.
- Result (`s5_09_train_fast_20261228_170934`, crashes and landings of 200, flights to the hills of 100, bad weather, about 4 m/s): pilot 69 crashes, 181 landings, 81 arrived; network 0: 4, 136, 99; network 1: 25, 151, 95. So fast flight works, but no network reaches the goal for landings. The hills flight of network 0 was a separate check by Claude, not saved in `results/`. Karol's decision (2026-12-28): network 1 flies the way, because its flight is much calmer. The old pilot takes over at the target when the drone is slower than 0.75 m/s, tilted less than 10 degrees and at most 15 m from the target (Karol's rule). Result (`s5_10_handover_20261228_175405`, worlds 100-199): 93 of 100 flights reach the target and are held there. The landing itself is not tested yet.
- For later (Karol's idea 2026-12-27): an interface for choosing the scenario, for example base wind, gusts and payload.
- Done when: flight without collision in 90 out of 100 trials on terrain outside the training set.

### 6. Search

- We do: the call as a probability map (where the person may be), battery, three methods: grid flight, Bayesian search (the map changes after every place viewed), and finally RL.
- You learn: Bayes' theorem in practice, area search, fair comparison of methods.
- Room for psychology: the map can reflect how lost people behave.
- Done when: you know the percentage found and the time for each method. The winner stays, even if it is the grid.

### 7. The drone's eyes

- We do: scenes in Blender (people, snow, light, fog), a dataset with automatic labels, a YOLO detector.
- You learn: synthetic data, what to randomise and why, precision, recall, mAP, the gap between simulation and reality.
- Yourself: randomisation rules, label checks, evaluation on real photos. AI through MCP: models, materials, light, Blender scripts.
- Done when: you know the score on scenes outside the training set and on real aerial photos.

### 8. Delivery mission (end of version 1)

- We do: connecting the parts; equipment choice from the rule table; choosing between landing, a drop or only the position; return to base; reaction to a low battery. At the end, the first film and README.
- You learn: system integration, state machine, failure analysis.
- Done when: you know the percentage of successful missions and the three most common causes of failure.

### 9. Evacuation (version 2)

- We do: a heavier drone, hover with a winch and stretcher above trees or a slope, transport to hospital, return to base.
- You learn: how a load on a line changes flight, stability, retraining after changing the drone.
- Simplifying assumption: the person is already secured in the stretcher. In a real operation someone has to do that.
- Done when: transport without collision and without large swinging in 90 out of 100 trials.

### 10. Dispatcher: the drone decides by itself

- We do: the decision on equipment, strategy, and which drone flies and when, given an uncertain call; comparing the rule table with a learning method; an effectiveness versus speed slider.
- You learn: decisions under uncertainty, cost function, explaining the model's decisions.
- Option: an LLM agent turns a voice or text call into data for the drone and writes a report on the operation.
- Done when: you know in which scenarios learning helps and in which rules are enough.

### 11. Demo and portfolio

- We do: a film of a full operation, a README with decisions and limitations, a comparison of experiments, a simple dashboard.
- You learn: experiment tracking (MLflow), telling the story of a project.
- Option for realism: a check in a simulator with the PX4 autopilot.

The thresholds are starting values and may change after the first results. We set no deadlines; completing the stage is what counts.

## Tools and when we need them

| When | Tool | What for |
|---|---|---|
| Stage 0 | VS Code, Git, GitHub, uv, Python 3.12 | work and code versions |
| Stage 1 | MuJoCo, NumPy, Matplotlib, Skydio X2 model from MuJoCo Menagerie | physics, 3D drone, plots |
| Stage 3 | Gymnasium, Stable-Baselines3 (installs PyTorch), TensorBoard | learning and progress preview |
| Stage 5 | NumPy, SciPy; option: rasterio and Tyrolean elevation data | world generator; real mountains |
| Stage 7 | Blender 5.2 LTS, an MCP server for Blender, Ultralytics YOLO | synthetic data and vision |
| Stage 9 | our own heavier drone model (MuJoCo, Blender) | evacuation |
| Stage 10, option | Claude API | dispatcher agent |
| Stage 11 | MLflow | comparing experiments |

We do not install everything at once. Everything except the Claude API is free. The laptop (RTX 5060, 32 GB RAM) is enough for the plan. We skip Isaac Sim, because it officially requires 16 GB of VRAM.

## Facts and sources (checked 2026-12-25)

- Terrain: Land Tirol provides laser-scan data for free, in 1.25 km2 sheets, GeoTIFF: https://tirol.gv.at/sicherheit/geoinformationen-karten/freie-laserscandaten-und-orthofotos . We check the terms of use and source attribution before publishing.
- Blender 5.2 LTS is supported until July 2028.
- Ultralytics YOLO is licensed under AGPL-3.0: fine for a public, open repo; a closed product needs a paid licence.
- Trial test: a simplified stage 3 (vertical movement only, no noise or wind) learned in about a minute on two CPU cores; 50 out of 50 test flights ended closer than 10 cm to the target, for 3 random seeds.
- An hfield terrain works with this drone model in one scene.
- The Skydio X2 model weighs 1.325 kg, so it suits version 1 but not carrying a person.
- Evacuation realism: in October 2026 the first case of moving a wounded person by drone was reported (Ukraine, a 98 kg machine): https://uavcoach.com/ukraine-drone-medevac/ . Sources give different payloads, from about 70 to 130 kg.
- Delivery realism: mountain rescuers in Bavaria are testing a drone that delivers up to 30 kg of equipment, also with a winch: https://www.bike-magazin.de/en/magazine/backgrounds/mountain-rescue-service-tests-dji-flycart-30-giant-drone-to-save-lives-in-mountain-accidents/
- Search with a map of the missing person's behaviour (psychological profile), Glasgow: https://eprints.gla.ac.uk/306445/1/306445.pdf
- Search with RL and a probability map, same group: https://arxiv.org/abs/2405.12800

## What we are not doing (for now)

A real drone, a drone swarm (two at most: light and heavy), one big network for everything, our own RL algorithm from scratch.

## Link to the roadmap

RL is in Phase 5, after deep learning. Until stage 4 we use ready-made PPO as a practical introduction. The maths track continues unchanged.

## Open decisions

- [x] Mission: described by Karol 2026-12-25 (Goal section)
- [x] What counts as successful help: the right help arrived, no time limit; faster gives a larger reward
- [ ] Weights: how many points for completion and how many for speed (set at stage 8)
- [x] Split into a light and a heavy drone: approved by Karol 2026-12-25
- [x] Split into versions 1 and 2: approved by Karol 2026-12-25. Evacuation to hospital is part of the project goal and is built second
- [x] Starting scenarios: hypothermia, severe bleeding, leg injury, unconscious person
- [x] Place: a large generated world, real mountains optional at the end
- [x] List of hard cases the world must contain (7 items)
- [x] Cables and wrong call: postponed
- [ ] Light drone model: Skydio X2 stays for stages 1-4. Before stage 5, test it with wind and a payload of about 1 kg, then keep it or choose a larger one, for example 5-10 kg (postponed by Karol 2026-12-25). A change means tuning the PID and training again
- [ ] Which MCP server for Blender (chosen before stage 7, when we also check compatibility with the Blender version)
- [x] Name: Rescue Drone Simulation (repo name: `autonomous-rescue-drone`, Karol's decision 2026-12-25)
- [x] Time: no fixed number of hours, at our own pace
