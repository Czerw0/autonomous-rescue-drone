# Theory notes

The most important ideas from each stage, in the order they came up. Examples use our drone.

## Stage 1: world and physics

### MuJoCo in three concepts

| Concept | What it is | For our drone |
|---|---|---|
| `model` | description of the world, usually constant during a flight | mass, shape, gravity |
| `data` | the state right now | position, speed, motor thrust |
| `mj_step(model, data)` | moves time forward by one small step | new position after one step |

Most used parts of `data`:

- `data.qpos`: position and rotation. `qpos[2]` is height.
- `data.qvel`: speeds. `qvel[2]` is vertical speed.
- `data.ctrl`: motor signals, one per motor. For the X2 they are newtons, from 0 to 13.

`<freejoint/>` in the XML lets a body move freely. Without it the body stays fixed in place.

Example: `experiments/s1_01_falling_box.py`

### Force, mass and acceleration

**a = F / m**

- Acceleration is in m/s², speed in m/s. a = 1 m/s² means the speed grows by 1 m/s every second.
- Without air, heavy and light objects fall equally fast. Gravity pulls a heavy one harder, but it is also harder to speed up, so the mass cancels out: a = (m · g) / m = g = 9.81 m/s².

### Thrust and hover

**a = (thrust − m · g) / m**, for a level drone, ignoring air drag

- Thrust above the weight: accelerates up. Below: accelerates down. Equal: a = 0.
- a = 0 means the speed does not change. A drone that is already moving keeps moving.
- Hover for the X2: 1.325 kg · 9.81 = 12.998 N in total, so **3.2495625 N per motor**.

Example: `experiments/s1_02_hover.py`

### Why constant thrust is not enough

With the mass rounded to 1.3 kg (less than 2% off), the drone sank from 5 m to 2.87 m in 5 seconds.
A small error in force acts all the time, so the speed error grows, and the height error grows even faster.
Real mass, wind and battery are never known exactly. The drone must measure its height and keep
correcting the thrust. This is feedback, the topic of stage 2.

### Tilt

Motors always push up relative to the drone, not relative to the ground. When the drone tilts,
its thrust splits into two parts (the angle is measured from level):

- vertical: **thrust · cos(angle)**, works against gravity
- horizontal: **thrust · sin(angle)**, pushes the drone sideways

The drone has no separate drive for sideways flight: to go somewhere, it must tilt.
It tilts when the motors work unequally: the side with stronger motors rises, the other side drops.

Example: `experiments/s1_03_tilt.py`

What the experiment showed (rear motors +0.01 N, front motors -0.01 N, same total thrust):

- The drone tilted forward, flew forward and lost height: from 5 m to 3.56 m in 3 seconds.
- At 56 degrees only cos(56°) = 0.56 of the thrust still held the drone up: about 7.2 N against a weight of 13 N.
- To keep its height while tilted, the drone needs more total thrust: weight / cos(angle).
- The tilt did not stop at a fixed angle. It grew faster and faster: 6 degrees after 1 s, 25 after 2 s, 56 after 3 s.
  A difference between motors sets how quickly the rotation speeds up, not the angle itself.

### Rotation keeps going

Same flight, but all motors return to equal hover thrust after 1 s:

- The tilt kept growing at a steady rate, about 12.5 degrees per second: 6 degrees at 1 s, 19 at 2 s, 31 at 3 s.
- Equal motors do not level the drone. They only stop speeding up the rotation. The rotation already there stays,
  just as a moving object keeps moving when no force acts on it.
- The drone still lost height (4.25 m at 3 s), because the growing tilt left less thrust in the vertical direction.

### Stopping a rotation and returning to level

Rear motors stronger for 1 s, then front motors stronger for 1 s, then all equal (`experiments/s1_04_stop_rotation.py`):

- Opposite push equally strong and equally long: the rotation stops, but the drone stays tilted at about 12.5 degrees.
- Opposite push twice as strong: the rotation stops earlier, then the drone starts rotating backwards.
  It passes level after about 2.5 s without stopping there.
- Returning to level and staying there takes two moves: rotate back, then brake again.
- Tilt changes the speed, not the flight direction at once. A drone tilted backwards can still be flying forwards.

### Why this matters for the neural network

In stage 3 the network will set the motor thrust itself. Karol chooses what it sees and what it is rewarded for.

- Angle alone is not enough: a drone can be perfectly level and still rotating. The network also needs the rotation speed.
- A reward for height alone says nothing about drifting sideways.

### Reading motor settings

- Height: compare the total thrust with the weight. Extra thrust lifts the drone only while the tilt is small.
  With constant unequal motors the tilt keeps growing, so the drone climbs first, then falls. In the exam flights
  with extra thrust, it was below its starting height again within about 3 seconds.
- Tilt: compare the motors with each other, not with hover. If all are weakened, the least weakened side is the stronger one.
- Diagonal: one corner stronger and the opposite one weaker means a tilt towards the weaker corner.

## Stage 2: a pilot without AI

### Feedback

In stage 1 the thrust was set once and never corrected. With feedback, the drone repeats a loop at every step:

1. Measure the height.
2. Compute the error: **error = target height − current height**. Positive means too low, negative means too high.
3. Correct the thrust based on the error, then start again.

The program that turns the error into thrust is called a **controller**.

### P: the proportional part

**correction = Kp · error**

- The bigger the error, the stronger the correction. Zero error means zero correction.
- The correction is added to the hover thrust, which holds the weight.
- `Kp` (the gain) is in newtons per metre. Example: Kp = 2 N/m and a drone 1 m too low give +2 N in total, so +0.5 N per motor.
- P looks only at where the drone is now, not at how fast it is moving.

### What P alone does: it overshoots

Example: `experiments/s2_01_p_controller.py` (start 4 m, target 5 m, Kp = 2 N/m)

- The drone did not stop at 5 m. It swung around the target: up to 5.86 m, down to 4.25 m, up to 5.67 m, and so on.
- At the moment it passes 5 m, the error is zero, so the correction is zero too. But the drone is still moving
  at about 1.1 m/s, and with no net force it keeps moving.
- Above 5 m the error is negative, so the correction pushes down. That is why it does not climb forever.
- It behaves like a weight on a spring: P pulls towards the target but does not brake.
- The swings shrink only because of air drag. With the air switched off, the drone swings between 4 and 6 m
  and the swings do not shrink. With air, it still misses the target by more than 10 cm after 2 minutes.

### Switching the motors off above the target

Variant of the same script: P below 5 m, no thrust above 5 m.

- The drone still does not settle. It swings between about 4.15 m and 5.06 m, on average at 4.59 m, so below the target.
- Above the target the full weight pulls it down (9.81 m/s²), so it turns back after a few centimetres.
  Below the target P pushes up much more weakly (at most about 1.5 m/s² for a 1 m error).
- A stronger push back is not a brake. The drone returns to 5 m almost as fast as it left, only in the other direction.

### D: the braking part

- P asks "how far is the target?". D asks "how fast am I moving?" and pushes against the movement.
- The faster the drone moves, the stronger the braking. A drone that stands still gets no D correction.
- `Kd` is in newtons per 1 m/s, written N·s/m. Example: Kd = 1 and a speed of 1.1 m/s give a correction of 1.1 N in total.
- D (derivative) means the rate of change of the error. The target stands still, so the error changes exactly
  as fast as the drone moves, only with the opposite sign. That is why the vertical speed is enough.
- P and D together are called a **PD controller**.

Result of `experiments/s2_02_pd_controller.py` (start 4 m, target 5 m, Kp = 2 N/m, Kd = 1 N·s/m):

- One clear overshoot to 5.32 m (P alone: 5.86 m), then a dip to 4.89 m.
- From 5.8 s on, the drone stays within 10 cm of the target. P alone did not manage that even in 2 minutes.
- D starts braking before the target, while P still pushes up.

### Choosing Kd: too weak or too strong a brake

Same flight, Kp = 2 N/m, only Kd changes:

| Kd [N·s/m] | Highest point | Stays within 10 cm of the target |
|---|---|---|
| 0 | 5.86 m | not even after 2 minutes |
| 1 | 5.32 m | after 5.8 s |
| **3** | 5.0003 m, practically no overshoot | after 2.9 s |
| 7 | 4.95 m, no overshoot | after 7.8 s |
| 10 | 4.87 m, no overshoot | not within 10 s |

- Brake too weak: the drone is quick, but overshoots and swings.
- Brake too strong: no overshoot, but the drone creeps towards the target.
- With a strong brake, the speed settles where P and D cancel out: speed ≈ Kp · error / Kd.
  The closer the target, the smaller the push from P, so the drone gets slower and slower.

Karol's choice: **Kd = 3**, because it is fast and almost without overshoot.

### When is a flight successful

At the latest **2 s + 1 s per metre** after the start, the drone is within 10 cm of the target and stays there
until the end of the 15 s flight.

- The rule needs a fixed part: speeding up and braking take time even on a short distance.
- "Stays there" matters: without it, a drone that only flies through the target would count.
- The rule is set before the exam and does not change afterwards. Otherwise we would fit the rule to the result.
- Every controller flies exactly the same random flights (same seed), so the difference comes from the controller.

Result of `experiments/s2_03_exam.py` (seed 2, start and target between 2 and 8 m, exact mass, no wind):

| Controller | Successful flights |
|---|---|
| P (Kp = 2) | 3 of 100 |
| PD (Kp = 2, Kd = 3) | **100 of 100** |

The three successes of P are flights that started within about 10 cm of the target, so P had almost nothing to do.

### Unknown payload: PD stops below the target

Example: `experiments/s2_04_payload.py` (start 4 m, target 5 m, the controller does not know the payload)

| Payload | Kp | Kd | Height after 10 s |
|---|---|---|---|
| 0.56 kg | 2 | 3 | 2.27 m, standing still |
| 0.81 kg | 2 | 10 | 1.41 m, still sinking |
| 0.21 kg | 10 | 10 | 4.79 m, standing still |

- When the drone stands still, D gives nothing. Only P can carry the payload, and P gives thrust only when there is an error.
- So the drone stops where P exactly balances the payload: **remaining error = payload · 9.81 / Kp**.
  Example: 0.56 kg · 9.81 / 2 = 2.7 m below the target. This is called the **steady-state error**.
- A larger Kp makes the error smaller, but never zero.

### I: the part with memory

- When the drone hangs still below the target, it is not falling, so D sees nothing. P sees the error,
  but always gives the same push. Only one thing says that the thrust is too small: **the error does not go away**.
- I adds up the error over time: every step adds **error · dt**, where dt is the length of one step (0.01 s).
  The sum is in metres times seconds: 2 m of error lasting 3 s gives 6 m·s.
- **I correction = Ki · sum of the error**. As long as the drone is below the target, the sum grows, and so does the thrust.
  When the error is zero, the sum stops changing, but it does not disappear: I remembers the thrust it has found.
- Short summary: P looks at the present, I at the past, D at where the drone is heading.
- All three together are called a **PID controller**.

Result of the PID with 0.5 kg payload (start 4 m, target 5 m, Kp = 2, Ki = 0.55, Kd = 3), measured without the 3D window:

- First the drone sinks to 3.15 m, because the sum starts at zero and needs time to grow.
- Then it climbs back and stays within 10 cm of the target from 8.1 s on. After 30 s it is at 5.00 m.
  PD with the same payload would stop about 2.5 m below the target.
- The price: without a payload the same PID overshoots to 5.27 m. PD did not. The sum collected on the way up
  keeps pushing after the drone reaches the target.
- 8.1 s is too slow for our success rule, which allows 3 s for 1 m. The values were chosen for a drone without payload.

### Tuning with a grid search

Karol's grid search (`experiments/s2_05_pid_controller.py`) flies many combinations of Kp, Ki and Kd without the 3D window
and keeps the one with the lowest score. The score adds up the error over time, the overshoot and the error at the end.

- Fine grid, step 0.01, 343 combinations: best Kp = 5.63, Ki = 3.10, Kd = 3.27, score 1.6206. The worst had 1.6478.
  Differences this small do not matter in flight.
- On the tuned flight (4 m to 5 m, 0.5 kg) the drone stays within 10 cm from 2.4 s on. The limit is 3 s.
- A fine grid finds the best point only inside its own range. Search wide with big steps first, then narrow down.
- The values were tuned on a single flight. As in machine learning, a good score on the training data does not prove
  that it works on new data. Tuning flights, validation flights and exam flights must be kept apart.

Result of `experiments/s2_06_payload_validation.py` (seed 10, start and target 2-8 m, unknown payload 0-1 kg):

| Controller | Successful flights |
|---|---|
| PD (2 / 0 / 3) | 1 of 100 |
| PID (5.63 / 3.10 / 3.27), tuned on one flight | 29 of 100 |

- PD cannot carry an unknown payload, so it stops too low.
- PID passes 19 of 27 flights with a payload below 0.25 kg, but 0 of 21 above 0.75 kg.
- In 84 of 100 flights PID goes past the target by more than 10 cm, in half of the flights by more than about 1 m.
- The tuned flight was a success, but the values do not carry over to other distances and payloads.

### Integral windup

- I is there to find the missing constant force, for example an unknown payload. Flying to the target is the job of P.
- On a long flight the error is large simply because the drone has not arrived yet. I adds it up anyway.
  From 2 m to 8 m the sum can reach about 6 m·s. With Ki = 3.1 that is almost 19 N, more than the drone weighs,
  and it keeps pushing after the drone reaches the target. This is called **integral windup**.
- The controller cannot ask "is the payload heavy?", because it does not know the payload. It only sees height and speed.
- Simple fix: add up the error only close to the target (`I_ZONE_M`). Far away, P does the work and I waits.
  Close to the target, an error that does not go away really means a missing force.

Result with `I_ZONE_M = 1.0` and Kp = 5, Ki = 3, Kd = 3.5 (same 100 validation flights): PID passes 27 of 100.

- All 50 flights with a payload below 0.5 kg end on the target, but some of them too late.
- 39 of 50 flights with a heavier payload never reach the target: they hang more than 10 cm below it after 15 s.
- Reason: outside the zone I does not work, so the drone behaves like PD and stops at **payload · 9.81 / Kp** below the target.
  If that is more than 1 m, the drone never enters the zone, and I never starts.
- So the zone and Kp must fit together: Kp has to be strong enough to bring the heaviest payload into the zone.

### What will the neural network control? (preview of stages 3 and 4)

| Option | The network sets | Who computes the thrust |
|---|---|---|
| A. Directly | the thrust | the network itself, there is no PID |
| B. Tuning | Kp, Ki, Kd during the flight | PID |
| C. Layers | the target, for example the height or speed | PID |

- Kp, Ki and Kd are not needed to control the thrust. They are the settings of one particular formula.
  In option A the network replaces the whole formula.
- Stage 3 uses A, because then network against PID is a fair comparison. C returns in stage 4 (control layers).
- B is a real method (gain scheduling), but the network could then only do what a PID can do.

### Choosing Kp and Kd by calculation

- Kp from the payload: the drone must get into the zone, so **Kp > payload · 9.81 / I_ZONE_M**.
  For 1 kg and 1 m this gives Kp > 9.81. Exactly 9.81 is not enough, some margin is needed.
- Kd from Kp and the mass: **Kd ≈ 2 · √(Kp · mass)** is the weakest brake without an overshoot (for P and D alone, without I).
  Check: Kp = 2 and 1.325 kg give Kd = 3.3. Karol found 3 by trying.
- When Kp grows, Kd must grow too, otherwise the drone starts swinging.
- These formulas give a starting point. The validation flights decide.

Karol's tuning on the validation flights (Kp = 30, zone 1 m, one value changed at a time):

| Ki | Kd | Successful flights |
|---|---|---|
| 3 | 2.3 | 22 |
| 3 | 5.3 | 44 |
| 3 | 8.3 | 42 |
| 3 | 12.3 | 41 |
| 8 | 12.3 | 77 |
| 12 | 12.3 | 91 |
| 15 | 12.3 | 96 |
| **18** | **12.3** | **100** |

- First the brake: a larger Kd removed the swinging. Then the score stopped growing, because the brake was no longer the problem.
- Then Ki: with a small Ki the drone found the missing force too slowly and missed the time limit.
- When changing one value stops helping, something else is the limit.
- The validation score is slightly too optimistic, because the values were chosen on these very flights.
  Only an exam on new flights gives the final score.

### Stage 2 final score

`experiments/s2_07_final_exam.py`, 100 new flights (seed 20), unknown payload 0-1 kg, gains frozen before the exam:

| Controller | Successful flights |
|---|---|
| PD (3 / 0 / 4) | 3 of 100 |
| **PID (30 / 18 / 12.325, zone 1 m)** | **96 of 100** |

- Validation gave 100, new flights gave 96. The drop is normal, because the gains were chosen on the validation flights.
- With 100 flights, a result of 96 means a true success rate of roughly 90 to 98%.
- All 4 failures look the same: a short flight down (less than 1 m) with a heavy payload (0.7-1 kg).
  They all reached the target, only 0.03 to 0.15 s too late.
- Why down is harder: above the target the error is negative, so I first pushes **down**, up to about 5 N.
  A heavy payload needs up to about 10 N **up**. The drone drops 0.3 to 0.5 m below the target, and only there does I start to add up
  in the right direction. On the way up, I pushes in the right direction from the start.

## Stage 3: first live learning

### The reinforcement learning loop

Nobody tells the network the right thrust. It tries, gets points, and does more of what brought more points.

| Term | What it is | For our drone |
|---|---|---|
| observation | what the network sees at each step | chosen by Karol |
| action | what the network can do | the thrust, the same for all four motors |
| reward | points for each step | chosen by Karol |
| policy | the network: observation in, action out | replaces the PID formula |
| episode | one attempt from start to end | one 15 s flight |

One step: the network sees the observation, chooses the action, MuJoCo computes the next state, the drone gets a reward.
Then the loop repeats. It is the same feedback loop as in stage 2, only the formula is replaced by a network.

Difference from supervised learning: there are no correct answers in the data. The network creates its own data by flying,
and the reward only says how good the result was, not what should have been done.

The network knows only what is in the observation. Anything missing there does not exist for it.

### What makes a good observation

- It must change with the situation. A number that is the same in every flight (such as Kp, Ki, Kd) carries no information.
- It should describe **now**. Where the flight started does not matter any more: at the same height, with the same speed
  and target, the right thrust is the same, wherever the drone came from.
- Fewer, more useful numbers are easier to learn from.
- Observation is what the network sees, action is what it sets. The motor thrust is an action.
- Four separate motors would let the drone tilt and crash. In stage 3 it only flies up and down, so one thrust is enough.
  Separate motors come back in stage 4.

### Observation for stage 3, step 1 (exact mass)

| Number | What it tells the network | Same role in PD |
|---|---|---|
| error = target − height | how far and in which direction | P |
| vertical speed | whether to brake | D |

- Speed 0 already means "standing still", so rest does not need its own number.
- The error replaces two numbers, height and target. From 2 m to 3 m and from 6 m to 7 m the task is the same,
  so the network learns it once and not separately for every height.

### Reward

- The reward is a number after every step. The network looks for behaviour with the largest **sum of rewards in the whole flight**.
- It does not know our intention. It optimises exactly what we wrote down, not what we meant.
- Finding a way to collect points without doing the task is called **reward hacking**.

Exercise: +1 for every step in which the drone is closer to the target than one step before, otherwise 0.

- Karol's exploit: creep towards the target forever. Moving 1 mm per step earns the same +1 as moving fast,
  so creeping collects a point in all 1500 steps. An honest flight arrives in about 2 s, hovers, and earns only about 200 points.
- Another exploit: swing around the target. Every approach earns points again, and moving away costs nothing.
- The mistake: the reward pays for **approaching**, but we want the drone **to be at the target**.
- Test for every reward: compare the sum of points for the flight we want and for the laziest or strangest flight we can imagine.
  The good flight must win.

### Designing the reward: Karol's idea and the simplest version

Karol's idea: reward for being near the target, a time penalty that starts only after the time limit, and a large bonus
with the end of the flight after 2-3 s within 5 cm of the target.

- The network sees only the error and the speed. It does not see the time or how long it has already stayed at the target.
  A reward that depends on something the network cannot see looks random to it. It would need extra observations.
- A bonus only at the end is a **sparse reward**: a beginner that moves at random almost never earns it, so it learns little from it.
  Small rewards at every step show the direction. The sparse bonus comes back in stage 4.
- A penalty for distance at **every step** already contains the time penalty: every second away from the target costs points.

Simplest version: **reward = −|error|** at every step. Sums for a flight that starts 1 m from the target (1500 steps, calculated):

| Behaviour | Sum of rewards |
|---|---|
| flies there quickly and stays (like PD with 2 / 0 / 3) | about −150 |
| creeps at a constant speed for the whole flight | about −750 |
| swings 1 m up and down around the target | about −950 |
| does not move | −1500 |

The exam still uses the success rule from stage 2. The reward teaches, the success rule judges. They do not have to be the same.

Karol's decision for step 1: **reward = −|error|**, observation = error and vertical speed.

### Penalty or reward?

- The network only compares sums of points. In a flight of fixed length, −|error| and 10 − |error| lead to the same best behaviour,
  because every flight gets the same extra points.
- The sign matters when the flight can **end early**:
  - only penalties: ending early stops the losses, so the drone may learn to crash on purpose;
  - only rewards: ending early stops the income, so the drone may delay finishing the task.
- Rule of thumb: penalties push to finish quickly, rewards push to keep going. Holding a height is "keep going",
  so if a crash ends the flight, use positive points for being near the target or a large penalty for the crash.

### How PPO learns, in short

1. The network flies with some randomness: it does not always choose the thrust it thinks is best, it tries values around it. This is **exploration**.
2. After about 2000 decisions it checks which attempts gave more points than expected, and which gave fewer.
3. It changes its weights a little: better attempts become more likely, worse ones less likely.
4. It throws the old data away, collects new flights and repeats.

PPO limits how much the network may change in one update. A too large change could destroy what it has already learned.

- **gamma** (0.99) says how much future points count. A reward one decision later counts 0.99, a reward 100 decisions
  (5 s) later about 0.37. With gamma 0 the drone would look only at the very next step.
- **Learning curve**: the mean reward of a training flight over time. Here it is always negative, and closer to 0 is better.
- The random **seed** sets the first weights and the random attempts. Another seed gives another training.

Result of `learning/s3/s3_02_train.py` (seed 0, gamma 0.99, test flight from 3 m to 6 m):

- Before training: the drone sinks slowly, from 3.0 to 2.5 m in 6 s. A new network gives an action close to 0, which is almost hover.
- After 8192 decisions (about 27 flights): it reaches the target, but overshoots to 6.45 m and swings.
- After 16384 decisions: it reaches 6.0 m without an overshoot and stays there.
- Later it flies faster and faster. The last network is near the target after 1 s, but overshoots again, to 6.30 m.
  The reward does not forbid an overshoot, it only counts distance from the target. Arriving sooner earns more than the overshoot costs.
- The mean reward grew from about −480 to −44. It is a mean of the last 100 flights, so it reacts late:
  the test flight was already good when the mean was still around −400.

Result of `learning/s3/s3_03_exam.py` (step 1, exact mass, 100 new flights, seed 30):

| Pilot | Successful flights | Median time to target | Median overshoot | Largest overshoot |
|---|---|---|---|---|
| PD (2 / 0 / 3) | 100 | 3.5 s | 0.00 m | 0.00 m |
| network | 100 | **1.0 s** | 0.15 m | **0.86 m** |

### Does a shorter flight or a stricter time limit reduce the overshoot?

- The time limit is only in the exam. The network never sees it, so changing it does not change how the drone flies.
- Test by Claude: 3 trainings with 5 s flights and 3 with 15 s flights. The largest overshoot was 0.45-0.58 m and 0.46-0.75 m.
  With 3 trainings each, this is no clear difference. A time pressure rewards arriving fast, not braking.
- The typical (median) overshoot changes between trainings from 0.00 to 0.15 m, with the same settings.
  So a part of it is **training randomness**. One training is not enough to judge a setting.
- To change the behaviour, change the reward.

### Where should the speed penalty work?

Karol's idea: penalise the speed only within 10 cm of the target.

- The zone is 20 cm wide. At 4 m/s the drone crosses it in 0.05 s, which is one decision of the network.
  The network gets the penalty at most once or misses it completely, and it comes too late to brake.
- Crossing the zone faster means fewer steps with a penalty, so the penalty partly rewards the wrong behaviour.
- A penalty everywhere, weight · |speed|, does not forbid fast flying: speed added up over time is the **distance flown**.
  A direct flight of 3 m costs the same penalty, fast or slow. An overshoot of 0.5 m adds 1 m of extra way, there and back,
  and only that costs more.

Result of `learning/s3/s3_04_speed_penalty.py`, reward = −|error| − weight · |speed| (3 trainings per weight, validation seed 31):

| Weight | Successful flights | Median time to target | Largest overshoot |
|---|---|---|---|
| 0 | 100, 100, 100 | 0.65-0.75 s | 0.42-0.70 m |
| **0.2** | 100, 100, 100 | 1.0-1.5 s | **0.00-0.18 m** |
| 5 | 0, 0, 4 | not reached in 15 s | (does not matter) |

- Weight 0.2 almost removes the overshoot. The price is about half a second. It is still much faster than PD (about 3.5 s).
- Weight 5: 1 m of way costs 100 points, and waiting 1 m from the target costs 20 points per second.
  Flying pays off only after 5 s, and gamma makes such distant points count much less. So the drone does not fly to the target.
- A side goal (calm flight) needs a small weight. If it is too large, it replaces the main goal.
- The three trainings with the same weight differ, so compare weights, not single trainings.

### Step 2: unknown payload, what must the network see?

- With only error and speed, two drones hanging still 20 cm below the target look the same, with or without a payload.
  The network must give both the same thrust, but they need different ones.
- **Correction (2026-12-26):** this does not mean that a network with two numbers must fail. It can react very strongly to a small error.
  This is like a PD with a huge Kp: the remaining error is payload · 9.81 / Kp, so with Kp = 500 a 1 kg payload costs only 2 cm.
  In a trial by Claude (one training, 150,000 decisions) such a network passed 96 of 100 flights.
  An error always remains, but it can fit within 10 cm. Whether the third number helps must be measured.
- `dt_s` does not help: it is always the same number (0.05 s), so it carries no information. In the PID it was only
  a part of the sum: **error sum += error · dt**. The information is in the **sum**.

Karol's decision for step 2: the third number is **the last action** (the thrust the network set one decision earlier).

- How it can reveal the payload: the network sees what it did (thrust), and what came of it (speed and error).
  Example: thrust well above hover, but the drone does not rise, so something heavy is hanging from it.
- The network can also use it as memory: "keep the last thrust, and add a little, as long as I am too low".

### Fine-tuning

- Every training now saves its network in `learning/models/<experiment>/`. Fine-tuning loads it and continues the training
  on a new task, instead of starting from random weights.
- It helps when the tasks are similar. The network already knows how to fly and brake, and only has to get used to the payload.
- The number of inputs must be the same. A network with two inputs cannot be continued with three.
- To compare two versions fairly, both must start in the same way: both from zero or both from a trained network.
- Always measure the network **before** fine-tuning. The network from step 1, which never saw a payload, already passes
  88 of 100 flights with an unknown payload (validation seed 32). Fine-tuning is worth only what it adds to these 88.

Result of `learning/s3/s3_05_payload.py` (unknown payload 0-1 kg, 150,000 decisions from zero, validation seed 32):

| Version | Successful flights (3 trainings) | Mean |
|---|---|---|
| `no_last_action` (error, speed) | 96, 70, 93 | 86 |
| `last_action` (error, speed, last action) | 92, 94, 97 | 94 |

- The version with the last action was better on average and more even. But most of the difference comes from one weak training (70),
  and the other results overlap. Three trainings are not enough to prove that the last action helps.
- For comparison: PID passed 96 of 100 on its own exam.

Why flights fail (all three trainings with the last action and two of the three without it):

- Every failure has a heavy payload (more than 0.8 kg) and a flight **down**. In most of them the drone hits the ground and stays there.
- The action allows at most twice the hover thrust, 26 N for all motors. With 1 kg the drone weighs 22.8 N,
  so only 3.2 N is left for braking: about 1.4 m/s². The empty drone can brake with 9.8 m/s².
- The PID in stage 2 could use the full 52 N of the motors. So the comparison was not fair: the limit was set by Claude in the environment.

Karol's decision: from `s3_06` the network may use the full motor power, 0 to 52 N, as the PID did (`full_thrust=True`).
Action −1 is motors off, 0 is hover without a payload, 1 is full power. Networks from s3_02 to s3_05 do not fit this setting,
because the same action now means a different thrust.

Result of `learning/s3/s3_06_full_thrust.py` (unknown payload 0-1 kg, 150,000 decisions from zero, validation seed 32):

| Largest thrust | Successful flights (3 trainings) | Median time to target | Largest final error |
|---|---|---|---|
| 26 N (`last_action` in s3_05) | 92, 94, 97 | 1.3-1.4 s | 4.1 m (on the ground) |
| **52 N** | **100, 100, 100** | **0.8 s** | **2 cm** |

- No drone hits the ground any more. The network was able to learn, but it did not have enough thrust to brake.
- When learning fails, check first whether the task is possible with the given actions, and only then change the reward or train longer.
- The overshoot is still there in some flights: at most 0.53-0.70 m, usually 0.

### Stage 3 final score

`learning/s3/s3_07_final_exam.py`: exactly the 100 flights of the stage 2 exam (seed 20), unknown payload 0-1 kg:

| Pilot | Successful flights | Median time to target | Largest overshoot | Median final error |
|---|---|---|---|---|
| PID (30 / 18 / 12.325) | 96 | 1.96 s | 0.48 m | 0.0 cm |
| network, training 0 | **100** | 0.75 s | 0.64 m | 0.8 cm |
| network, training 1 | **100** | 0.68 s | 0.74 m | 0.9 cm |
| network, training 2 | **100** | 0.63 s | 0.81 m | 0.6 cm |

- All three networks also pass the 4 flights that the PID failed. They were trained from different random starts, so the result is repeatable.
- The network is better at speed. The PID is better at precision: I removes the remaining error completely, the network leaves almost 1 cm.
- The largest overshoot is bigger for the networks, but it is rarer: more than 10 cm in 10-18 flights, for the PID in 52.
- 100 of 100 does not mean "never fails". It means a true success rate of roughly 96% or more. 100 against 96 on 100 flights
  is a small difference. The gain in speed is the clearer one.
- The PID was tuned by hand with 3 numbers, the network with 150,000 decisions. A better tuned PID could also be faster.

### Time step

- MuJoCo computes the world in small steps of 0.01 s. During one step the forces are treated as constant.
  A smaller step is more accurate but slower, and a too large one can make the simulation unstable.
- The network decides every 5 steps, so every 0.05 s. Between decisions the thrust stays the same.
- These are two different settings: the **physics step** (how accurate the world is) and the **decision step** (how often the pilot reacts).

Result of `learning/s3/s3_08_decision_step.py` (the network from s3_06, trained with a decision every 0.05 s, no new training):

| Decision every | Successful flights | Median overshoot | Median swing in the last 5 s |
|---|---|---|---|
| 0.05 s | 100 | 0.00 m | 0.00 m |
| 0.10 s | 74 | 0.01 m | 0.04 m |
| 0.25 s | 0 | 0.67 m | 1.44 m |
| 0.50 s | 0 | 2.89 m | 5.01 m |

- Karol predicted an irregular flight. Correct: with rare decisions the drone keeps a strong thrust for too long and swings around the target.
- A pilot that reacts strongly must react often. A delay turns strong corrections into swinging. The same is true for a PID with a large Kp.
- The decision step is a part of what the network has learned. We keep 0.05 s. If it ever changes, for example because
  the camera in stage 7 is slow, the network must be trained again with the new step.

### Looking ahead: overshoot and landing

- Why it overshoots: the reward counts distance and, weakly, speed. Arriving sooner saves more points than a short overshoot costs.
- Karol: high in the air a small overshoot does not matter, but at landing it means a crash. The same error has a different
  price in different places, so the reward for landing must be different from the reward for flying.

## Stage 4: flight to a point and landing

### Why sideways flight is harder than height

- Height: thrust changes the vertical speed directly. One decision, one effect.
- Sideways there is a chain: **motor difference → rotation speed → tilt → sideways speed → position**.
  The motors act only on the first link. The position reacts last, with a delay.
- With the height held, the sideways acceleration is **g · tan(tilt)**: 10 degrees gives 1.7 m/s², 20 degrees 3.6 m/s².

### Control layers

Instead of one pilot that does everything, each layer gives an order to the one below:

| Layer | Question it answers | Output |
|---|---|---|
| Position | where am I, where is the target? | wanted speed |
| Speed | am I flying at the wanted speed? | wanted tilt and total thrust |
| Tilt | am I tilted as ordered? | difference between the motors |

- Each layer is simple and can be tested alone, from the bottom up.
- A lower layer must be clearly faster than the one above. Otherwise the upper one corrects an order that has not been carried out yet.
- The network can replace the upper layers and leave balancing to an ordinary controller (option C from stage 2).
  It then does not have to learn from zero how not to fall over.

### Karol's decision: the network controls all four motors

- There is no tilt controller below the network (option A from stage 2). It must learn to balance, fly and brake at once.
- The layers above still describe the physics: the network has to discover this chain by itself.
- The price: longer training, and when something fails it is harder to tell which part is the cause.
- Easy to hard: first a point up to 2 m away on each axis, in the air, without landing. Then further away, then landing.
- The decision step is 0.02 s instead of 0.05 s, because balance needs quicker reactions than height.

### A crash ends the flight

In stage 3 every flight lasted 15 s. Now a flight ends early when the drone turns past 90 degrees, touches the ground
or flies more than 10 m away from the target. So the sign of the reward starts to matter (see "Penalty or reward?" in stage 3).

### Observation and reward for flight to a point (Karol's decisions)

- Observation, 21 numbers: position (3), offset to the target in x, y, z (3), velocity (3), rotation matrix (9), rotation speed (3).
- The offset is the error from stage 3, now with a direction on three axes. Without it every flight looks the same at the start,
  so the network could not know which way to fly.
- The tilt alone is not enough: a level drone can still be rotating. That is why the rotation speed is there.
- Reward: **−(|x| + |y| + |z|)** of the offset at every step, **−1000** for a crash.
- Why the crash must cost so much: hovering 2 m away for a whole flight gives 500 · (−2) = −1000 points in total. With gamma 0.99 the network
  feels about −200 of it, because far future points count less. The penalty for a crash must be larger than that,
  otherwise the cheapest thing is to crash at once.

### The size of the reward numbers matters

The first trainings failed: 99, 100 and 100 crashes in 100 flights (`s4_02_fly_to_point`, reward as above, 500,000 decisions).
Raising the crash penalty to −10,000 and −100,000 did not help. Comparison made by Claude, 400,000 decisions, 2 trainings per version, 50 test flights:

| Reward | Crashes | Median final distance |
|---|---|---|
| −distance, crash −1000 | 99-100 of 100 (the run above) | - |
| 10 − distance, crash −1000 | 49 and 50 of 50 | - |
| **(−distance, crash −1000) / 100** | **0 and 0 of 50** | 0.25-0.32 m |
| (10 − distance, crash −1000) / 100 | 0 and 0 of 50 | 0.29-0.30 m |

- Dividing everything by 100 does not change which flight is best. It only makes the learning possible.
- Likely reason: PPO trains two networks at once. The **policy** flies, the **critic** predicts the sum of future points.
  With sums in the thousands the critic makes huge errors. PPO limits the size of one update for both networks together,
  so the critic uses up almost the whole limit and the policy hardly changes.
- That is why a larger penalty makes it worse, not better.
- Rule of thumb: rewards of about −1 to 1 per step, and a crash of about −10.

Karol's run with the smaller numbers (`s4_02_fly_to_point_20261226_165621`, 500,000 decisions, 100 test flights): **0, 0, 0 crashes**,
median final distance 25, 21 and 23 cm, largest 30 cm. The network can fly, but it stops next to the target.

### Bonus for being at the target (Karol's idea)

- At 25 cm from the target the drone loses only about 0.003 points per step, so there is little to gain from the last centimetres.
  A bonus near the target makes them worth more.
- A position is three decimal numbers. The drone will practically never be **exactly** at the target, so `position == target` never gives the bonus.
  It needs a zone: distance smaller than a chosen radius.
- A small zone is precise, but a beginner rarely finds it (sparse reward). A large zone is easy to find, but does not force precision.

Karol's runs with bonus zones (100 test flights, 0 or 1 crash per network): median final distance 16-27 cm, no clear gain. Two separate reasons:

1. **Order of the conditions.** `if d < 0.2 ... elif d < 0.1` never reaches the second level: 0.05 is also smaller than 0.2,
   so the first condition always wins. Check the smallest zone first. A zone of 0 can never be reached.
2. **Uneven action (mistake by Claude).** Action +1 added 9.75 N to a motor, −1 took away only 3.25 N. In training the network adds random attempts
   to its actions, and with this scale they lift the drone on average. The network learned to compensate for that. In the test
   there is no randomness, so the drone hung 14-25 cm **below** the target, although in x and y it was almost exact.

Now one unit of action changes the thrust equally in both directions. Comparison by Claude (500,000 decisions, 2 trainings each, 50 test flights, no crashes):

| Version | Median final distance |
|---|---|
| correct order only | 11.4 and 10.6 cm |
| even action only | 7.5 and 6.1 cm |
| **both** | **3.1 and 2.8 cm** |

- Training score and test score can differ, because the training flies with random attempts and the test without them.
  When they disagree, look at **where** the error is (here: only in height), not only at how large it is.
- Networks saved before this change do not fit the new environment.

Karol's run after both corrections (`s4_02_fly_to_point_20261226_172148`, 600,000 decisions, one zone of 5 cm with a bonus of 1.0, validation seed 40):

| Training | Successful flights | Crashes | Median final distance |
|---|---|---|---|
| 0 | 85 | 15 | 2.9 cm |
| 1 | 95 | 5 | 3.9 cm |
| 2 | **100** | 0 | 2.7 cm |

- One small zone was enough, several levels were not needed.
- Every failed flight is a crash. No flight was too late or drifted away. All crashes are the drone turning past 90 degrees,
  almost always to far, diagonal targets, and mostly within the first 1.2 s: when it tilts hard to speed up or to brake.
- The reward counts distance and crashes, but says nothing about flying close to tipping over.
- These are validation flights, used to choose the version. The stage result needs an exam on new flights.

### Continuing the training of a network that already flies

- `START_FROM` in `s4_02` loads the networks of an earlier run instead of random weights. The network keeps balancing and flying,
  and learns only what the changed reward asks for.
- It works only when the observation, the action and the network size stay the same. The reward may change.
- The first moments can look worse: the critic still predicts points of the old reward and must adjust.
- The old files stay untouched, so a failed attempt costs nothing.
- A fair comparison: a changed reward against the same extra training **without** the change.
  Otherwise it is not clear whether the new reward helped or simply the longer training.

### Tilt penalty and the control training

All six trainings continue the same three networks for 600,000 decisions (validation seed 40, 100 flights each).
With the penalty: Karol's run `s4_02_fly_to_point_20261226_174012`, 0.5 per degree, divided by 100. Without: control run by Claude, not saved in the project.

| | Successful flights | Crashes | Median of the largest tilt | Flights above 45 degrees |
|---|---|---|---|---|
| before (3 networks) | 85, 95, 100 | 15, 5, 0 | not measured | not measured |
| longer training, no penalty | 100, 93, 92 | 0, 7, 8 | 41, 44, 50 | 43, 49, 60 |
| **longer training, with penalty** | **100, 98, 100** | 0, 2, 0 | 43, 39, 42 | 45, 35, 44 |

- Fewer crashes with the penalty: 2 against 15 in 300 flights. This suggests that it helps, but three trainings per version are not a proof.
- It hardly changes the typical tilt. A penalty for every degree costs the same everywhere: the drone accepts it, because arriving sooner earns more.
  It does not say that 45 degrees is a limit. A limit needs a penalty that starts near the limit and is clearly felt above it.
- Flights above 45 degrees are the ones with a far target to the side: 2.1 m on average, against 1.1 m for the others.
- Is a limit possible? At 30 degrees the sideways acceleration is 5.7 m/s². Speeding up and braking over 2.8 m then takes about 1.4 s,
  and the rule allows 4.8 s. So there is plenty of time to fly more gently.

### Exam of the flight to a point

`learning/s4/s4_03_point_exam.py`, seed 41, 100 new flights, networks from `s4_02_fly_to_point_20261226_174012`:

| Network | Successful flights | Crashes | Median time to target | Median final distance | Largest tilt | Flights above 45 degrees |
|---|---|---|---|---|---|---|
| 0 | **100** | 0 | 1.26 s | 2.2 cm | 84 degrees | 38 |
| 1 | **100** | 0 | 1.32 s | 2.0 cm | 74 degrees | 28 |
| 2 | **100** | 0 | 1.28 s | 1.5 cm | 81 degrees | 36 |

- The pass mark of 95 is reached by all three networks. 100 of 100 again means "roughly 96% or more", not "never fails":
  on the validation flights one of these networks crashed twice.
- The exam covers only targets up to 2 m away on each axis and a start from a hover. It says nothing about longer flights.
- Not solved yet: about a third of the flights exceed 45 degrees.

### Routes: why the drone got lost

`learning/s4/s4_04_route.py`, seed 50, smooth routes of 8 points, networks trained only on single targets
(`s4_04_route_20261226_180513`; the second row was measured by Claude):

| What the network sees | Full routes (3 networks) | Crashes |
|---|---|---|
| with its position in the world | 0, 0, 0 of 100 | 52, 46, 23 |
| the same networks, position always reported as the start point | **100, 100, 100** | 0, 0, 0 |

- In training the drone was never more than about 2 m from the start on each axis. The network got used to such numbers.
  Around 8 m away it saw a position it had never met, and reacted badly. This is called leaving the **training distribution**.
- The position was not needed at all: the way to fly depends on where the target is **relative to the drone**.
- Rule: do not give the network numbers that it does not need. It can start to rely on them, and it shows only in a new situation.
- A perfect exam did not reveal this, because the exam had the same short distances as the training.

### Routes: why the drone stops at every checkpoint

- Measured speed at a checkpoint: about 0.4-0.5 m/s, on average 1.0-1.2 m/s on the whole route. The drone almost stops at every point.
- It does what it was taught: the reward paid for staying at the target. It also does not know what comes next, so it cannot prepare a turn.
- Karol's idea: it should see **2 points further ahead**. After the last point the final target is repeated,
  so three equal offsets mean "stop here".
- New observation in `learning/envs/route_env.py`, 24 numbers: offsets to 3 points (9), velocity (3), rotation (9), rotation speed (3). No position.
- The old networks can still be used: the weights are moved to the new inputs, and the inputs for the 2 new points start with zero weight.
  The moved networks fly 50 of 50 routes before any new training, so nothing learned is lost.

### Why the drone kept stopping at the checkpoints

Karol's first route training (`s4_05_train_route_20261226_182348`, 600,000 decisions, bonus 0.5 per checkpoint, 2.0 per step at the end) changed almost nothing:
the speed at a checkpoint was 0.46, 0.34 and 0.69 m/s after, against 0.43, 0.39 and 0.54 before. Full routes: 100, 82, 97.

Karol's idea: pay the final reward several times, so that arriving sooner gives more points. The thinking is right, and the reward already works
this way, because 2.0 comes at every step. But the network does not feel it from far away: with gamma 0.99 and 50 decisions per second,
a reward 8 s ahead counts 0.0003 of its value. A larger final reward does not change that.

What Claude measured (100 validation routes, 2-3 trainings per row):

| Start | Reward | Speed at a checkpoint | Full routes |
|---|---|---|---|
| old networks | Karol's, also with gamma 0.997 | 0.3-0.6 m/s | 86-100 |
| old networks | for progress | 0.4-0.7 m/s | 74-100 |
| zero, 1.5 million decisions | Karol's | 0.4-0.9 m/s | 0 |
| **zero, 1.0 million decisions** | **for progress** | **1.2-1.5 m/s** | 96, 68, 83 |

- **Reward for progress**: points for every metre by which the way to the end gets shorter. Flying faster pays at once, in the same second,
  so the far end does not have to be felt. Going back costs the same points, so circling does not pay. Passing a checkpoint changes nothing in it.
- **A strong habit**: the old networks practised stopping at a target for over a million decisions. Fine-tuning did not remove that.
  Continuing the best network saves time when the new task extends the old one. Here the new task contradicts it.
- The price: the fast networks often fail to stop well at the final target. They do not crash. More training did not fix it
  (73, 60, 67 full routes after 1.5 million).

Karol's training with the reward for progress, from zero (`s4_05_train_route_20261226_184634`, 1,000,000 decisions, validation seed 60):

| Training | Full routes | Crashes | Median time | Speed at a checkpoint | Median of the largest tilt | Routes above 45 degrees |
|---|---|---|---|---|---|---|
| 0 | 74 | 0 | 10.6 s | 1.05 m/s | 36 | 6 |
| 1 | 95 | 0 | 11.0 s | 1.18 m/s | 46 | 55 |
| 2 | 89 | 0 | 10.9 s | 1.02 m/s | 41 | 27 |

- The drone flies through the checkpoints more than twice as fast as before (0.34-0.69 m/s) and never crashes.
- The first attempt at this reward had a mistake: the whole remaining way was subtracted at every step. Crashing at once cost −10,
  hovering −12, so the drone learned to flip over at the start. Before every training compare three sums:
  a good flight, hovering and a crash. The good flight must win and the crash must be the worst.

### Jumping at the checkpoints

Measured by Claude on the networks of `s4_05_train_route_20261226_184634`, 40 validation routes each:

- **Before** a checkpoint the drone slows down from about 1.4-1.7 to 1.0-1.3 m/s, because it has to hit a zone of 10 cm.
- **At** the checkpoint the current target changes in one moment to a point 1-2 m away. In the next decision the motors jump by about 0.6
  (the whole range is 2), and the rotation grows from about 20-40 to over 200 degrees per second within 0.1 s. This is the visible jump.
- Of 20 lost routes, 19 were lost at a checkpoint and only 1 at the final target.
- Karol's guess: the radius is too small, so aiming is hard. **Confirmed.** The same networks on 100 validation routes, without any new training:

| Checkpoint radius | Full routes (3 networks) | Median time | Speed at a checkpoint | Routes above 45 degrees |
|---|---|---|---|---|
| 10 cm | 74, 95, 89 | 10.6-11.0 s | 1.0-1.2 m/s | 6, 55, 27 |
| **20 cm** | **100, 100, 100** | 8.6-9.2 s | 1.4-1.7 m/s | 4, 36, 10 |
| 30 cm | 100, 100, 100 | 8.0-8.7 s | 1.6-2.0 m/s | 2, 21, 6 |

- Before training longer, check whether the task itself is not harder than it needs to be.
- Karol's second idea: a reward for changing the motor thrust smoothly. Right after a checkpoint every motor jumps by 4-5 N in one decision,
  in the rest of the flight by about 0.1 N. All four motors behave similarly. The penalty would be for the difference between two
  actions in a row. The network must then also see its last action, otherwise the penalty looks random to it.

### Longer training did not help

Karol expected the lost routes to be only a matter of longer training. `s4_05_train_route_20261226_185222` continued the networks
for 2,000,000 more decisions with the 10 cm radius: full routes went **down** from 74, 95, 89 to 50, 73, 79.

- The mean training reward stopped growing after about 800,000 decisions and later fell (training 0: from 38 to 18).
- More training is not always better. PPO keeps changing the network, also when it has nothing more to gain, and can lose what it knew.
  This is why every run is saved, and the next one continues the best run, not the last one.
- With the 20 cm radius (Karol's decision) both the shorter and the longer trained networks fly 99-100 of 100 routes.
  The difficulty was in the task, not in the amount of training.

### Training with the 20 cm radius, and saving the best moment

`s4_05_train_route_20261226_190540`, 500,000 more decisions: full routes went from 100, 100, 100 to 93, 93, 84, the median time from
8.6-9.2 s to 8.1-9.5 s, and network 1 crashed 4 times. The mean reward was highest after about 250,000 decisions and then fell.

- The reward pays for speed, so a network that already flies every route can only gain by taking more risk.
- Now every training tests the network every 50,000 decisions on separate routes and keeps the **best moment**, not the last one.
  The start network also takes part. This is called early stopping with checkpoints, as in ordinary deep learning.
- Among the moments with at least 95% full routes, the one with the smallest motor jump wins.

### Penalty for jerky motors: plain or squared?

| How the motors change by 0.55 | Sum of the change | Sum of the **squared** change |
|---|---|---|
| in one decision | 0.55 | 0.30 |
| in 5 equal steps | 0.55 | 0.06 |

- The plain penalty costs the same for a jump and for a gentle change, so it does not ask for smoothness. The squared one does.

### Where the jump really comes from: the target jumps

The squared penalty (weight 0.5) makes the jump smaller, but slowly: from 0.55-0.63 to about 0.41-0.49 after 500,000 decisions.
The reason is in the observation. At a checkpoint all visible points move by 1-2 m in one moment, and a network that sees a sudden change reacts suddenly.

Test by Claude without any new training: after a checkpoint the visible points **slide** to the next ones (starting networks, 40 routes each):

| Slide time | Full routes | Median time | Largest motor jump | Largest rotation |
|---|---|---|---|---|
| 0 s (jump) | 40, 40, 40 | 8.7-9.1 s | 0.55-0.63 | 206-221 deg/s |
| 0.2 s | 40, 40, 40 | 9.2-9.6 s | 0.10-0.11 | 160-167 deg/s |
| 0.4 s | 40, 40, 40 | 10.1-10.4 s | 0.05-0.06 | 94-101 deg/s |
| 0.6 s | 40, 40, 40 | 10.9-11.3 s | 0.03-0.04 | 68-75 deg/s |

- Smooth input gives smooth output. It is often easier to fix what the network sees than to fight the effect with the reward.
- The price is time, because the drone turns towards the next point a little later.

### Choosing the version for the routes

Run `s4_05_train_route_20261226_191545` (penalty for jerky motors, weight 0.5) lowered the jump from 0.55-0.64 to 0.40-0.53,
but full routes fell from 100, 100, 100 to 97, 94, 95 and 5 crashes came back. The same comparison with the sliding target (0.2 s, validation seed 60):

| Networks | Full routes | Crashes | Median time | Motor jump |
|---|---|---|---|---|
| **before the penalty (`184634`)** | **100, 100, 100** | 0, 0, 0 | 9.2-9.7 s | 0.10-0.11 |
| after the penalty (`191545`) | 98, 98, 96 | 1, 0, 0 | 8.4-9.2 s | 0.07-0.09 |

- Chosen: the networks from before the penalty, with a slide of 0.2 s. A slightly larger jump is a fair price for no crashes.
- The rule for saving the best moment accepted 95% of routes, so it exchanged safety for smoothness. The rule decides what "best" means.

### Exam of the routes

`learning/s4/s4_06_route_exam.py`, seed 62, 100 new routes of 8 points, networks `184634`, slide 0.2 s:

| Network | Full routes | Crashes | Median time | Speed at a checkpoint | Motor jump | Routes above 45 degrees |
|---|---|---|---|---|---|---|
| 0 | **100** | 0 | 9.6 s | 1.43 m/s | 0.10 | 3 |
| 1 | **100** | 0 | 9.0 s | 1.68 m/s | 0.11 | 31 |
| 2 | **100** | 0 | 9.7 s | 1.30 m/s | 0.10 | 10 |

- Karol still sees the drone slow down at some checkpoints. He decided to leave it and to go on with landing.

### Landing: what the simulator does not tell us

- Test by Claude: the drone was dropped from 0.35 m with the motors off, at 0 to 3 m/s and tilted up to 30 degrees.
  It always ended level and still. In the simulator nothing breaks, and this drone is low and wide, so it does not tip over on flat ground.
- So "did not tip over" is too easy on flat ground. The limits for a safe touchdown (speed, tilt, place) must come from our rule.
- Height matters now: the offset to a landing point on the ground also tells the network how high it is.

### Landing without learning to land

`s4_07_landing_test` (seed 80, 100 routes that end in a 15 cm zone on flat ground, networks `184634`, no landing training):

| Network | Good landings | Failures |
|---|---|---|
| 0 | 1 | 73 too slow, 19 outside the zone, 4 fell over, 3 too fast |
| 1 | **97** | 2 too fast, 1 fell over |
| 2 | **97** | 2 too slow, 1 too fast |

- The networks learned to brake and stop at the last point. When this point lies on the ground, stopping there is a soft landing.
- All three networks had 100 of 100 in the route exam. Only the new task showed that network 0 is different.
- Karol's decision: network 1 becomes the pilot, no landing training for now.

Slopes, first test by Claude (40 routes each, network 1): 40 of 40 at 0, 10, 15 and 20 degrees.

- The drone stays level until it touches the ground with one side, then the motors stop and it settles on the slope.
- Without a drone pilot, only sitting on the ground: at 20 degrees it slides less than 7 cm, at 30 degrees 32 cm, at 40 degrees it rolls down.
  So the limit comes from the ground and friction, not from the network. The friction here is that of a dry surface, wet grass or snow will be worse.
- The first version of this test was wrong: the ground looked tilted in our numbers, but not in the physics. It showed only because the drone
  stood perfectly level on a "20 degree slope". Always check a new world with a simple case whose result is known.

### Exam of the landing

`learning/s4/s4_08_landing_exam.py`, seed 81, network 1, new routes of 8 points that end with a landing. Karol gave no prediction.

| Ground | Good landings | Median time | Median touch speed | Largest end distance | Failures |
|---|---|---|---|---|---|
| flat | **99 of 100** | 10.2 s | 0.05 m/s | 5.6 cm | 1 fell over in the air |
| slope 5-20 degrees | **98 of 100** | 10.2 s | 0.07 m/s | 4.3 cm | 1 outside the zone (1.5 m/s, tilted 53 degrees), 1 too fast (0.56 m/s) |

- All three failures ended after 8.1-9.1 s, earlier than the median flight. Two of them touched the ground too fast, the third fell over on the way.
- The few landings in the 3D window all looked good. Rare failures show only in a large test.

### Why it lands, and why the old reward could not teach landing

- Karol's answer: the network already learned to brake at a point, and a landing is the same with the motors stopped at the end.
- The reward of the routes pays 0.1 for every step within 5 cm of the final target. A landing ends the flight, so it ends the payments too.
  Hovering just above the ground for 5 s is 250 steps, up to 25 points. The best plan for this reward would be to hover and never land.
- A reward for landing therefore needs a large one-time prize for the good touchdown, larger than all that hovering can still earn.

### Take off, land, and again on a steeper slope

- Karol's idea, test `s4_09_hops_test`: flat ground, then landings on 5, 10, 15 and 20 degrees, then flat ground again. Each take-off starts where the drone landed.
- New for the network: it always started level in the air. Now it starts on the ground, tilted as much as the slope.
- In a sequence the chances multiply. With 98% for one hop, five hops in a row succeed in 0.98^5 = 90%.

Result (seed 90, 100 sequences, no prediction). First row: Karol's run. The other rows: the same sequences with a longer slide of the visible points.

| Slide | Full sequences | Median time of a hop | Rotation, 95th percentile | Tilt, 95th percentile |
|---|---|---|---|---|
| 0.2 s | 73 | 10.7 s | 193 deg/s | 36 deg |
| 0.4 s | 94 | 11.4 s | 128 deg/s | 27 deg |
| **0.6 s** | **97** | 12.3 s | 95 deg/s | 22 deg |

- A calmer input gave a calmer flight and fewer failures, again without training. 94 and 97 are too close to call one better in safety.
- The exams of the routes and of the landing were flown with 0.2 s. The new setting needs an exam with a new seed.

### Propellers hit the slope (found by Karol)

- The landing rule checks speed, tilt and place, but not which part touches the ground. A test sees only what its rule asks about.
- Measured with a slide of 0.2 s: a propeller touched the ground during or after the touchdown in 32 of 94 landings at 5 degrees, 66 of 80 at 10,
  68 of 77 at 15 and 68 of 75 at 20 degrees, up to 5 cm deep. On flat ground never. A real drone would break its propellers.
- The reason is the shape: the X2 model has no legs, it lies on its belly, and the propellers are only 5-8 cm above it.

### Legs, and a second mistake with the tilted ground

- Karol's decision: the drone gets legs (6 cm below the belly, no mass, so the flight does not change), and a propeller that touches the ground means a failure.
- MuJoCo noticed a touch of the tilted ground only when the drone was already 3-5 cm inside it. A quick filter of collisions still used the level floor
  from the start of the program. **All slope results above are therefore wrong**, also the 98 of 100 in the exam. Flat ground was not affected.
- How it was found: the legs sank equally deep at every stiffness. When a setting that should matter changes nothing, the cause is somewhere else.
- After the fix (network 1, slide 0.6 s, not an exam):

| Test | Result |
|---|---|
| no legs, 60 slopes of 12-20 degrees | 0 landings, a propeller hit the ground every time |
| legs, flat ground (seed 85) | 100 of 100 |
| legs, slopes 5-20 degrees (seed 85) | 93 of 100 |
| legs, sequences of 5 hops (seed 90) | 77 of 100, most failures on 20 degrees |

- Why it fails on steep slopes: the drone still flies sideways when a leg meets the slope. In 400 landings on 15-20 degrees it depended on how far
  the zone was to the side of the last checkpoint: less than 10 cm 67 of 67, 40-50 cm 58 of 74.
- Karol's decision: the zone lies at most 10 cm (was 50 cm) to the side of the last checkpoint. The same tests again: flat 100, slopes 94 (was 93),
  sequences 87 (was 77). 10 of the 13 broken sequences failed on 20 degrees, 9 of them because the touch was too fast.
- So flying sideways was only a part of the cause. 67 of 67 came from a small group of flights, and a small perfect group promises too much.

### Second exam of the landing

`learning/s4/s4_08_landing_exam.py`, seed 84, network 1, with legs, the propeller rule, a slide of 0.6 s and a vertical approach. Karol gave no prediction.

| Ground | Good landings | Failures |
|---|---|---|
| flat | **100 of 100** | none |
| slope 5-20 degrees | **98 of 100** | 2 too fast, both on slopes above 17 degrees |

- After the exam Karol changed the look of the legs: from the middle of the body to four sides. The feet stay in the same places.
  The tests on the same routes gave the same results as before (100 flat, 94 slope, 87 sequences), so the exam still holds.

## Stage 5: large world and weather

### Wind and payload: what is the limit of the drone, and what of the pilot?

- Wind pushes with a force that grows with the square of its speed: twice the wind, four times the push. To stay in place the drone
  must lean into the wind, so that a part of the thrust pushes back.
- A payload changes the weight and leaves less spare thrust. The motors give at most 52 N together.

Calculated for our drone (a steady wind, hovering in place):

| Drone | Weight | Most thrust / weight | Lean at 5 m/s (push 0.6 N) | at 8 m/s (1.6 N) | at 12 m/s (3.6 N) |
|---|---|---|---|---|---|
| empty, 1.325 kg | 13.0 N | 4.0 | 3 deg | 7 deg | 16 deg |
| with 1 kg | 22.8 N | 2.3 | 2 deg | 4 deg | 9 deg |

- The heavier drone leans less in the same wind, because it has more thrust to lean. It has less spare power, though.
- These numbers say what the motors allow. Whether our network can use it is another question, only a test answers it.
  A weak drone needs a new model, a weak pilot needs training.
- The network has no input for wind or weight. It sees only their effects: speed, tilt and distance from the target.
- MuJoCo works out the push of the wind from inertia / mass. A larger mass alone would make the drone "smaller" and the wind weaker
  (0.9 N instead of 1.6 N at 8 m/s), so the test scales the inertia too. The payload tests of stages 2 and 3 changed only the mass.
- The push is a simplification, not a measurement of a real X2. The test wind is steady, gusts come later.

### Result: the pilot of stage 4 in wind and with a payload

`learning/s5/s5_01_wind_payload.py`, seed 100, the same 100 routes in every condition, landing on flat ground.
Karol's prediction: about 10 landings in the wind and about the same with the payload, none given for both together.

| Condition | Landings | All 8 checkpoints | Failures |
|---|---|---|---|
| calm | 100 | 100 | none |
| wind 8 m/s | 42 | 56 | 45 too slow, 13 outside the zone |
| payload 1 kg | 0 | 0 | 91 too slow, 9 fell over |
| both | 0 | 0 | 95 too slow, 5 fell over |

Where the pilot stops when it only has to hover at one point (one flight of 10 s for each row):

| Condition | Distance from the point |
|---|---|
| calm | 1 cm |
| wind 8 m/s | 17 cm, downwind |
| payload 0.25 / 0.5 / 1 kg | 5 / 8 / 15 cm too low |

- With 1 kg it holds still on a quarter of the spare power, so the motors are not the limit in a hover.
- An error of 17 cm is larger than the landing zone (15 cm) and almost as large as a checkpoint (20 cm).
- Not explained yet: with 1 kg the hover error is below 20 cm, but in 52 routes the drone did not reach even the first checkpoint.

### Why the pilot hangs too low: the same problem as PD in stage 2

- The network has no memory. The same observation always gives the same motor settings.
- It learned with an empty drone: at the target give the hover thrust, below the target give a little more, the lower the more.
- With 1 kg the hover thrust is too small, so the drone sinks until the "little more" equals the extra weight. This happens 15 cm too low.
  There it stands still: the network does give more power, but only as much as is needed to stop sinking. PD stopped at 4.79 m instead of 5 m for this reason.
- Wind does the same sideways: the drone is pushed away until the lean that comes from the error balances the push.
- In stage 2 the I part solved it, because it adds up the error over time. The network needs something with a similar role.

| Possible new input | What it gives | Weak side |
|---|---|---|
| the last 4 motor settings | "I already give more and still do not rise", so it can add to what it gave before | in stage 3 the benefit was not proven |
| the error added up over time (3 numbers) | the I part, ready to use | windup, and it is unclear what to add up while flying through checkpoints |
| the wind and the weight as numbers | the cause itself | a real drone would have to measure them |

- An old network does not fit a new observation. It can still be kept: new inputs start with weights of zero, so at first it flies exactly as before.

### Gusts: a small addition to the wind is a large addition to the push

- Wind is given in knots (Karol's decision), 1 knot = 0.514 m/s. A gust adds its speed to the base wind, but the push grows with the square.
- Calculated for the empty drone, hovering in a steady wind of this speed:

| Wind | Push | Lean |
|---|---|---|
| 15 knots | 1.5 N | 7 deg |
| 15 + 5 = 20 knots | 2.7 N | 12 deg |
| 15 + 20 = 35 knots | 8.2 N | 32 deg |

- A gust is also harder than a steady wind of the same speed, because the drone has to change its lean quickly.

### Training in random weather (domain randomization)

- Every practice flight gets its own wind (0-20 knots, any direction) and payload (0-1 kg), chosen by Karol. The network is not told the values.
  It must find a way of flying that works for all of them, instead of learning one case by heart.
- `learning/s5/s5_02_train_weather.py` compares two versions: A sees its last 4 motor settings, B does not. Everything else is the same:
  start from the pilot, reward, practice weather, number of steps. Only then can a difference be credited to the new input.
- Each version learns three times, because one training can be lucky or unlucky.
- The tests also repeat the flights in calm air: a network can forget old skills while it learns new ones.
- B can improve too, by reacting more strongly to an error, like a larger Kp. The price of strong reactions is a jerky flight.

### Result of the first training in weather: it practised something else than the test

Run `s5_02_train_weather_20261227_150148`, 2 million steps (changed by Karol from 1 million), validation seed 101. No prediction recorded.

| Network | Landings in weather | Landings in calm air | Best moment |
|---|---|---|---|
| pilot of stage 4 | 46 | 100 | - |
| A (sees the last motor settings), three trainings | 46, 46, **88** | 100, 100, 100 | 0, 0, 400 thousand steps |
| B (does not), three trainings | 71, 46, 81 | 98, 100, 100 | 300, 0, 200 thousand steps |

- 46 means that no moment of the training was better than the start, so the saved network is still the pilot.
- In all six trainings the landings fell sharply in the end: from 19 of 40 at the start to 1-11 of 40 after 2 million steps.
- A repeated training of 600 thousand steps (check by Claude, not saved in `results/`) showed that the learning itself worked. On the practice routes
  the final error in weather fell from 12 cm to 3 cm in all six networks. Only the landings got worse.
- In two of three A trainings and one of three B trainings the drone mostly stops at the last checkpoint: it hovers, still, 20-30 cm to its side,
  just outside the 20 cm radius, also in calm air. In the two other B trainings it mostly lands outside the zone or too fast.
- Likely cause: in the practice routes the next point is always 1-2 m further to the side. In a landing the last point lies straight below.
  The network never practised this turn. The pilot could do it by luck, and nothing in the training protected that skill.
- Lesson: a rising reward says only that the network gets better at what it practises. The practice must contain what the test asks for.
- A against B is not decided: the differences between trainings of one version are larger than between the versions.

### Designing the reward for a landing

- Karol's decision (2026-12-27): the network practises real landings on the ground, with its own reward. This also gives it the turn straight down.
- Scale of the numbers: progress over a whole route with a landing is worth about 14 points, a crash costs 10. A prize much smaller than these is noise.
- The prize comes once, but the drone must meet it by chance before it can learn from it. Our pilot already lands in 46 of 100 flights, so it will.
- Points are worth less the later they come: gamma 0.99 for each 0.02 s step means that after 1 s (50 steps) 0.6 of the value is left, after 5 s 0.08.
  Waiting therefore already costs something, but only when there is a prize to wait for.
- Always check a reward by asking what the laziest and the most reckless drone would earn: one that hovers forever, and one that dives at the zone.

First version by Karol, checked by adding up its points on 20 flights in calm air before any training:

| Part | A good landing by the pilot (11.4 s) | Flipping over at once (0.16 s) |
|---|---|---|
| progress | +14 | 0 |
| tilt, squared, from 0 degrees | -5 | -1 |
| distance from the zone, squared | **-84,885** | -3,575 |
| below 0.5 m | -1 | 0 |
| end of the flight | +10 | -10 |
| **sum** | **-84,867** | **-3,586** |

- For this reward an immediate crash is the best flight, because it ends the penalties. The square makes a distance of 8 m cost 284 points in every step,
  while a step of progress earns about 0.02.
- Compare the parts of a reward on real flights before training. The largest one is what the network will really learn.
- A penalty for every step of a needed action (being low, leaning into the wind) also teaches the drone to avoid that action.

Second version: the distance penalty is gone, but the penalty near the ground was divided by the vertical speed instead of multiplied.

- Dividing turns it around: the slower the drone, the larger the number, and at a speed close to 0 it has no limit. The speed also has a sign
  (down is negative), so the penalty changes into a prize when the drone sinks. A drone hovering 35 cm above the zone got from -2,100,000 to +180,000 points.
- "Low and fast is bad" is a product: (how low) x (how fast). When either is zero, the penalty disappears.
- A tilt penalty counted from 0 degrees costs a good flight 14 points, as much as the whole progress earns.

The same flights with both parts corrected (20 routes each, in calm air / in random weather):

| Flight | Points |
|---|---|
| good landing | **23 / 23** |
| hovering 1 m above the zone until the time ends | 13 / 11 |
| hovering 35 cm above the zone | 13 / 12 |
| flipping over at once | -10 / -10 |

### Result of the training with real landings: the landing was no longer the main problem

Run `s5_03_train_landing_20261227_182813`, 1 million steps, reward by Karol (progress, tilt above 45 degrees, fast near the ground, +10 / -10),
new validation flights (seed 104):

| Version | Before | After, three trainings | Calm air after |
|---|---|---|---|
| A (sees the last motor settings) | **90** | 82, 88, 90 (no moment better than the start) | 99, 98, 100 |
| B (does not) | 80 | 86, 78, 79 | 87, 98, 94 |

- This training did not improve A. The big fall of the landings in s5_02 is gone, so practising what the test asks for did help with that.
- The best moment is chosen on only 40 flights. 37 instead of 35 landings there was luck, not progress.
- The most common failure now: the drone hovers without moving 20-35 cm from a checkpoint, just outside its radius of 20 cm, and waits until the time ends.
- Practice does not show this well: in training the network adds random attempts to its actions, and they push the drone out of such a dead point.
  With them the best A got stuck 1 time in 200 flights, without them 10 times.

Check without any training (by Claude, not saved in `results/`): the networks from before this training with a larger checkpoint radius, landings of 200 (seeds 104 and 105):

| Radius of a checkpoint | A landings | A stuck | B landings | B stuck |
|---|---|---|---|---|
| 20 cm | 176 | 10 | 157 | 20 |
| 30 cm | **187** | 0 | 147 | 0 |
| 40 cm | 187 | 0 | 136 | 0 |

- B is no longer stuck, but then it touches the ground too fast or outside the zone. A lands well once it gets there.
- A is better in this comparison, but it is one network of each version. The trainings alone (82, 88, 90 against 86, 78, 79) would not prove it.
- When a network does not improve, first look at how it fails. The reason may be a rule, not the network.

- Karol's decision: 30 cm. The points in the air only show the way, precision matters above the landing place.
- Check of the new pilot (`s5_02_train_weather_20261227_150148_A_seed2`) on 200 new flights in random weather (seeds 106 and 107): 181 landings,
  never stuck, 8 times fell over in the air, 9 outside the zone, 2 bounced off or slid away. In calm air 100 of 100.
- The pilot itself sees no trees or rocks, only the next 3 points. Something else must choose points that lead around obstacles.

### Gusts: first test of the pilot, no training

`learning/s5/s5_04_gusts.py`, seed 108, the same 200 flights for every strength. Wind 0-20 knots, payload 0-1 kg, gusts on top of the wind.
A gust comes after 3-8 s of break, lasts 1-3 s and grows for 0.5 s (accepted by Karol). A flight of 12 s has one or two gusts.

| Gusts | Landings | Touch during a gust |
|---|---|---|
| none | 180 of 200 | - |
| +5 knots | 177 | 21 of 26 |
| +10 knots | 172 | 18 of 26 |
| +20 knots | **157** | **14 of 37** |

- With +20 knots the touch is the weak moment: 143 of 163 flights that ended without a gust succeeded, but only 14 of 37 that ended in one.
- "Touch during a gust" counts the wind at the end of the flight, also for flights that ended in another way, for example in the air.
- A person would wait for the gust to pass. Our reward does not teach that directly: waiting only makes the prize come later.

### Is the reward for landing universal?

- No reward is universal. It fits as long as the task stays the same: reach the zone and land gently. Wind, payload and gusts make this task harder,
  but do not change what we want, so the reward stays. Keeping it also means that only one thing changes: the weather in practice.
- It must change when we want something new. It says nothing about trees, the battery or a smooth flight, so the drone does not care about them.
- Does it pay to wait for a gust to pass? With +20 knots about 14 of 37 flights that ended in a gust succeeded, so trying at once is worth about
  0.38 x 10 - 0.62 x 10 = -2.4 points. A sure landing 2 s later is worth 10 x 0.99^100 = 3.7. So waiting pays, and the network can discover it.

### Result of the training in gusts

Run `s5_05_train_gusts_20261227_185023`, 1 million steps, validation seed 109, landings of 200:

| Network | Calm air | No gusts | Gusts +10 | Gusts +20 |
|---|---|---|---|---|
| pilot before | 200 | 181 | 171 | 151 |
| **training 0** | **200** | **197** | **188** | **169** |
| training 1 | 200 | 192 | 185 | 166 |
| training 2 | 200 | 193 | 176 | 152 |

- What it learned: to catch itself after the start with a payload. The pilot fell over before the first checkpoint 13 times in every weather, networks 0 and 1 never.
- What it did not learn: landing in a strong gust. With +20 knots the pilot missed the zone 22 times, network 0 still 19 times.
  Without the falls at the start the pilot landed in 151 of 187 flights (81%), network 0 in 169 of 200 (85%), so almost all of the gain comes from the start.
- It does not wait for the gust to pass either: the median flight is as long as before (10.3 s against 10.5 s).
- A total score hides what has changed. Compare the reasons of the failures before and after, too.
- Network 0 is the best of three on these flights, so its numbers are slightly too good. The exam of stage 5 needs new flights.

### Do not land in a gust: a reward or a rule? (Karol's idea)

Check by Claude without any training (network 0 of s5_05, gusts +20, 200 flights for each of the seeds 109 and 112, not saved in `results/`).
The rule: when only the landing is left, the drone is above 0.4 m and a gust is on, its target is a point 1 m above the zone.

| Rule | Landings of 400 |
|---|---|
| none | 327 (82%) |
| wait during a gust and 0.5 s after it | 378 (95%) |
| the same, and also from 0.5 s before it | 379 (95%) |

- Without the rule a touch within 0.5 s of a gust succeeds in 143 of 202 cases (71%), any other touch in 184 of 188 (98%). So the idea is right.
- The 0.5 s before a gust gives nothing extra, and a real drone cannot know that a gust is coming.
- Why a rule and not a reward: the network sees no wind, so it cannot tell a gust from a strong steady wind, and it would be punished for something
  it cannot see. Points for not landing also have a trap: the drone earns the most when it hovers and never lands.
- The rule needs to know that a gust is on. In this check it got the truth from the simulator, a real drone would have to measure or estimate the wind.
- What can be said in one sentence and checked by a simple measurement is better as a rule. Learning is for what we cannot write down, like flying itself.

### Result of the waiting rule

`learning/s5/s5_06_wait_in_gusts.py`, new flights (seed 113), 200 for each strength, pilot: network 0 of `s5_05_train_gusts_20261227_185023`:

| Gusts | Lands at once | Waits for the end of the gust | Median time |
|---|---|---|---|
| none | 195 | 195 | 10.0 s, no change |
| +5 knots | 191 | 194 | 10.0 to 10.2 s |
| +10 knots | 182 | **191** | 10.1 to 10.3 s |
| +20 knots | 168 | **189** | 10.2 to 10.6 s |

- The drone now finds the gust by itself: it measures the wind and compares it with the calmest wind of the last 5 s. More than 3 knots above it is a gust.
- The network knows nothing about the rule. While the drone waits, it only gets another target: a point 1 m above the zone.
  This is the first piece of a layer above the pilot: the rule decides where to fly, the network decides how.
- The wind sensor has no noise yet.

### Generating terrain from noise

- White noise gives every point its own random height: spikes, not mountains. Smooth noise changes slowly, so neighbouring points are similar.
- Terrain is a sum of smooth noises: large waves make mountains and valleys, smaller and lower ones add hills and bumps.
- The same seed always gives the same world, so an error can be repeated. Training and exam get different seeds.
- Forest, rocks and meadow are not drawn by chance alone. They follow from the height and the steepness of the ground, by rules.

### Second training in gusts: nothing left to gain this way

- Run `s5_05_train_gusts_20261227_191920`: 500 thousand steps from the pilot, with the waiting rule in practice. In all three trainings
  no moment was better than the start (118 of 120 flights), so the saved networks are the pilot itself.
- The same 200 new flights (seed 114) for all of them: calm air 200, no gusts 198, +10 knots 196, +20 knots 188.
- When the start is already almost perfect, more practice mostly spoils something. The good numbers come from the rule, not from this training.

### The first generated world

- `learning/envs/world.py`: at first 200 x 200 m, a height every 1 m, a sum of three smooth noises. Look at it with `learning/s5/s5_07_show_world.py`.
- Rules, checked in this order, the last one wins: forest everywhere; clearings on ground flatter than 15 degrees; no trees on the highest 10%;
  rock where it is steeper than 35 degrees.
- In the first worlds 0-5 this gave 17-24% meadow, 62-71% forest, 5-21% rock and 218-253 trees.
- The first hills were too gentle: only 0-2% of the ground was steeper than 35 degrees. A rule means nothing without looking at what it produces.
- Check of the physics: a ray shot down in three places hits the ground at the height from our table.
- Then Karol added a town and flat ground. The world is now 400 x 200 m: town, meadows, hills. The hills are multiplied by a number that grows
  smoothly from 0 to 1 along the way from the town, so the ground is exactly flat in the town and there is no step where the hills begin.
- Now the hills of worlds 0-4 have 2-29% rock, so some worlds are easy and some hard. The drone stands safely on the roof of the hospital.
- Distance matters now: from the hospital to the far hills it is about 300 m. The pilot flies about 1-2 m/s, so this takes a few minutes.
- Water and swamps (Karol): a river winds through the meadows, swamps lie next to it and in the lowest places of the hills. In the physics a swamp is
  ordinary flat ground, so nothing would go wrong in a landing there. The ban has to come from our rule, from the map of zones.

### Finding a way around obstacles

Three layers, each with one question:

| Layer | Question | Method |
|---|---|---|
| planner | which way? | search on a map, no learning |
| rules | is it allowed now? | for example waiting in a gust |
| pilot | how to set the motors? | our network |

How the planner works:

1. **Grid.** The world is cut into cubes, for example 2 x 2 x 2 m. A cube is occupied when a tree, a building or the ground is in it.
2. **Margin.** Obstacles are made larger. The drone is about 0.5 m wide, passes a checkpoint within 30 cm and is pushed by gusts, so it needs
   a few metres. Then the planner can treat the drone as a single point.
3. **A\*.** For every cube: cost = the way flown so far + the straight distance that is still left. The cheapest cube is always checked next.
   The second part pulls the search towards the target. Because it never overestimates, the way found is the cheapest one on this grid.
4. **Price of a cube.** Not only the length: close to an obstacle and climbing can cost more. The planner is told what we value by its prices,
   as the network by its reward.
5. **Smoothing.** A way on a grid has sharp corners. It is shortened where the straight line is free, and cut into points every 1-2 m
   with gentle turns, because the pilot has practised only such routes.

- The highest tree has 15 m. So over the forest the planner will often choose to fly above the trees. This is right: real drones do it too.
  Going around matters at the start in the town, near slopes, and when the drone comes down to a person among the trees.
- Why not teach the network to avoid trees? The planner finds a way whenever one exists on the grid, needs no training, and its mistakes
  can be looked at. A network can get stuck behind a wall, because it sees only its surroundings.
- The weak side: the planner knows only what is on the map. For things that are not on it the drone needs a distance sensor:
  a new obstacle is added to the grid and the way is planned again. This is the second step.

### How high may the drone fly, and do real drones use a grid?

- Our simulation has no ceiling yet. The highest hills with trees reach 48-67 m above the town (worlds 0-19).
- Rule for ordinary drones in the EU (open category): at most 120 m from the closest point of the ground, so over a hill the limit rises with the hill
  (EASA, UAS.OPEN.010, checked 2026-12-27). Other operations need an authorisation. We did not check the rules for rescue services.
- Real drones do use such grids. A known one is OctoMap: cubes that are free, occupied or unknown, filled from a depth camera or a laser scanner.
  A 2016 paper (ICARCV) tested A* on OctoMap on real quadcopters about 0.7 m wide.
- Three differences from our first version: a real map is built during the flight and has errors, most cubes are unknown at the start, and
  large empty places are stored as one big cube to save memory.
- The size of a cube is a trade-off. Large cubes are fast, but close narrow gaps. Small ones are exact, but there are many more of them:
  half the side means 8 times more cubes.

### First flights from the hospital to the hills

Karol's wish: like a real drone. Before the start it knows the ground and the buildings, as from public maps, but not the trees. A laser scanner
(range 25 m, 1080 rays, every 0.24 s, no noise yet) finds them during the flight. They are written into the map as occupied cubes, and when they
block the way, a new way is planned around them.

`learning/s5/s5_08_fly_to_hills.py`, worlds 100-199, a target 6 m above a random clearing in the hills:

| Weather | Arrived | Collisions | Median time | Median speed | Way flown / straight line |
|---|---|---|---|---|---|
| calm | **100 of 100** | 0 | 210 s | 1.4 m/s | 1.10 |
| bad (wind 0-20 knots, gusts up to +10, payload 0-1 kg) | **100 of 100** | 0 | 219 s | 1.4 m/s | 1.10 |

- A perfect result must be checked. The same flights in bad weather with the scanner switched off (worlds 100-139): 19 of 40 arrived, 21 hit a tree.
  With the scanner 40 of 40, never closer than 3.3 m to a crown (approximately). So collisions are noticed, and the scanner is what saves the drone.
- A mistake found on the way (by Claude): smoothing left a gap of 3 m at the start of every new way. The pilot has practised steps of 1-2 m
  and stopped in front of the gap. In 3 of the first 8 flights it got stuck. The fault was in the points, not in the network.
- A search in Python is slow: planning the whole way takes 1-4 s. The simulation waits for it, a real drone would keep flying.
  A detour around one tree is planned only to a point 15 m behind it, so it is much shorter.
- The planner has no learning, so there is no training set. It was built on worlds 0-13, and the test worlds were new.

### Even flight and speed: why the drone jumped, and Karol's first reward for fast flight

- The drone sped up and braked 0.94 times per second, exactly as often as it passed the points of the way. After each point the target moved on.
  Now the target glides along the way 1 m in front of the drone. Without any training: 200 of 200 flights arrived, speed 1.7-1.8 m/s,
  mean acceleration about 0.3 m/s2 (before, in one flight in bad weather, 2.4 m/s2).
- With the target farther ahead the pilot flies faster (1.5 m: 2.7 m/s, 2 m: 3.8 m/s), but falls over in steep descents, which it has never practised.
- Check every part of a reward with two questions: does it have the right sign, and can it be earned without doing the task?
  A penalty that is subtracted twice becomes a prize. A prize for speed alone can be earned by circling in one place, a prize for speed along
  the way is much harder to cheat.
- Scale: at 5 m/s the progress of one step is worth 0.1. A part of the same size is not a small addition, it doubles the reward.
- A simple way to keep the signs right: `reward` only collects good things, `penalty` only bad things, both only with plus. There is exactly one
  minus, at the end: `reward - penalty`. Then test single steps by hand: a calm one, a shaky one, a strongly tilted one.
- Check a reward before the training: let the present pilot fly on purpose well, jerkily and too fast, and see whether the reward puts these
  flights in the right order. 60 random ways in bad weather, reward for one flight: even 44, shaken on purpose 12, shaken so hard that
  22 of 60 crashed -17.
- The pilot does not count the whole flight. With gamma 0.99 and 50 decisions per second it looks about 2 s ahead, so what counts is the reward
  per second. Flights without a crash: 1.85 points per second at 1.9 m/s, 3.4 at 3.9 m/s. Fast flight pays, as long as the drone does not crash.
- One network practises fast ways and landings, so both rewards need the same scale: 1 m of progress = 1 point, the same price of a crash.
- How large may the prize for a landing be? With gamma 0.99 a prize that comes 1 s (50 decisions) later is worth only 61%. Compare landing now
  with a certain landing 1 s later, crash -10: with a prize of 10 landing now pays above an 80% chance of success, with a prize of 50 already above
  67%. So a large prize alone teaches hurry. When the prize and the price of a crash grow together (50 and -50), the limit stays at 80%.
- A prize for landing must cover the price of the way to it. Measured on 97 good landings of the pilot, sum over the last 0.5 m above the ground:
  progress +0.44, penalty for speed near the ground -0.50, penalty for shaking -0.36. Together -0.42, so with a prize of 0.2 the drone earns
  more by hovering at 0.5 m than by landing. The prize has to be clearly larger than that, and also pay for the risk of a crash.

### Result of the training for fast flight

`s5_09_train_fast_20261228_170934`, 2 million steps, bad weather, points 2 m apart (about 4 m/s):

| Network | Crashes on 200 fast ways | Landings of 200, gusts +20 knots | Arrived in the hills of 100 | Mean acceleration in the hills |
|---|---|---|---|---|
| pilot | 69 | 181 | 81 | 2.1 m/s2 |
| 0 (800 thousand steps) | 4 | 136 | 99 (separate check) | 2.4 m/s2 |
| 1 (300 thousand steps) | 25 | 151 | 95 | 0.7 m/s2 |
| 2 (no better moment than the start) | 69 | 181 | not flown | |

- One network, two skills: while fast flight got better, the flights with a landing got worse, in all three trainings, although half of the practice were landings.
- "Too slow" does not mean that the drone is afraid to land. In a check of 80 flights network 0 ran out of time 10 times, and 9 of them were still on the
  way to the landing place, before one of the 8 checkpoints. Once above the zone it landed 64 of 71 times, the pilot 71 of 79.
- Possible reason, not tested: the landing flights still use separate points about 1 m apart that must be passed within 30 cm, the fast ways use a gliding target.
- The best moment was chosen by the sum of both skills. A sum hides a loss: +10 fast ways and -8 landings look like progress.
- Would more time help (Karol's question)? The same 200 landings without training: network 1 lands 151 times with the normal time, 163 with twice the
  time and 163 with four times. 12 flights never pass a checkpoint, however long they last. So a part was slow, and a part is stuck.

### Handover: the fast network flies, the old pilot holds (Karol's rule)

- Two networks, each does what it is good at. A rule decides who flies: slower than 0.75 m/s, tilt below 10 degrees, at most 15 m from the target.
- `s5_10_handover_20261228_175405`, 100 worlds, bad weather, the pilot must hold the drone for 8 s:

| Rule | Held | Fell on the way | Crash at the target |
|---|---|---|---|
| at once at the target | 92 | 5 | 3 |
| Karol's rule | **93** | 5 | 2 |
| Karol's rule with 20 degrees | 93 | 5 | 2 |

- The rule costs 0.3 s in the middle flight and 3.7 s at most. All handovers happened within 1 m of the target, so the 15 m never decided anything.
- The 2 crashes left are not the fault of the handover: in the same worlds the drone reached the target tilted by 60-66 degrees at 3.5-6.4 m/s, already falling.
