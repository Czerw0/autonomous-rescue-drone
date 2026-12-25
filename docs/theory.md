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
