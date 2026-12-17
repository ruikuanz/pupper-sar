"""The squat and the bob: a small knee bend the walking controller adds on top of the policy.

    python3 surfer/pose_offsets.py      # prints both messages and how far each bends

Why not a reference table (squat_reference.py, jump_reference.py)? A table only
*shows* the policy a motion; the policy decides what the legs do, and it
ignores any crouch it was not trained on (0.1 cm in simulation), so the old
squat was a 4 cm dip borrowed from the jump's wind-up that hopped about one
time in three. And the trained jump itself is hard on the joints and tipped
Pupper over once.

So the controller (pupper_gait_deploy neural_controller.cpp, param
pose_offsets, topic /sar_walk/pose_offset; the patch is
pupper/controller/pose_offset.patch) adds these joint offsets straight to the
policy's command, eased in and out, and stands the policy still while they
play. The policy is shown its legs where it put them, so it does not fight the
bend. Message: down_s, hold_s, up_s, then 12 joint offsets (rad, the policy's
joint order).

    squat  bend the knees a little, hold, come back up
    jump   "the bob": bend quickly and spring back up, feet never leave the floor

The offsets are the kinematic crouch (squat_reference.crouch_pose): every foot
DROP_M straight up toward the body, under the same spot, so the knees bend and
the hips follow and Pupper stays level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from squat_reference import STANDING, crouch_pose


@dataclass(frozen=True)
class Bend:
    drop_m: float   # how far the body comes down
    down_s: float   # easing down
    hold_s: float   # staying down
    up_s: float     # easing back up

    @property
    def seconds(self) -> float:
        return self.down_s + self.hold_s + self.up_s


BENDS = {
    "squat": Bend(drop_m=0.030, down_s=0.20, hold_s=0.70, up_s=0.25),   # held 0.40 s until 1 Dec: too short
    "jump": Bend(drop_m=0.035, down_s=0.12, hold_s=0.06, up_s=0.14),
}


def offsets(drop_m: float) -> np.ndarray:
    """The 12 joint offsets (rad) from standing for a crouch drop_m deep."""
    return crouch_pose(drop_m) - STANDING


def message(name: str) -> list[float]:
    """The /sar_walk/pose_offset message for one move."""
    b = BENDS[name]
    return [b.down_s, b.hold_s, b.up_s, *(round(float(v), 5) for v in offsets(b.drop_m))]


def seconds(name: str) -> float:
    return BENDS[name].seconds


if __name__ == "__main__":
    for name, b in BENDS.items():
        print(f"{name}: {b.drop_m * 100:.1f} cm over {b.seconds:.2f} s ->", np.round(message(name), 3).tolist())
