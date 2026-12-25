# Autonomous Rescue Drone

A drone in a 3D simulation that receives an emergency call, finds the person, and either delivers the right help or carries them to hospital.

## Problem

People who get lost or hurt in the mountains often wait a long time for help. Their exact position is unknown, and steep slopes, dense forest, wind and fog slow rescuers down. For someone with severe bleeding or hypothermia, that wait can decide whether they survive.

## Scope

Without a human pilot, the system receives a call with an approximate area and the person's condition, decides what the person needs, and carries out the whole mission. It is built in two steps.

**Version 1: find and deliver (light drone)**

- chooses its equipment before take-off,
- flies to the area and searches for the person with a camera,
- lands, drops the equipment nearby or reports the exact position,
- returns to base, and changes its plan when the battery is low.

**Version 2: evacuate (heavy drone)**

- decides whether the person needs to go to hospital,
- picks them up on a stretcher, with a winch where landing is impossible,
- carries them to hospital and returns to base.

## Out of scope

- A real drone or a drone swarm.
- One neural network that does everything. Each part is built and tested separately.
- Real medical procedures. The scenarios are simplified, and the person is assumed to be already secured in the stretcher.

## Success

- **Main metric:** the percentage of missions completed with the right help, measured on generated worlds the drone has not seen in training.
- **Second metric:** the time from call to help. It decides between versions of similar effectiveness.
- **Failed mission:** a collision, an empty battery or the wrong help. Any collision with a person is always a failure.

Every learned part is compared with a simple method, and the simple one stays if it wins.
