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
