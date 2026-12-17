"""Build the game's jump: the trained jump, made smaller so Pupper lands upright.

    python3 surfer/jump_reference.py               # writes surfer/references/jump_game.json
    python3 surfer/jump_reference.py --scale 0.7   # a bigger jump (less stable)

The walking policy jumps by following the table it was trained on
(pupper/references/jump.json, the policy's own jump_slot). Played as it is, that
jump goes about 22 cm up and lands nose-down: in simulation (sim/moves_sim.py,
40 robots with the spread of real ones) the body tipped 44 degrees on a typical
landing and the controller's tilt e-stop dropped Pupper in 1 jump in 10. On the
robot (30 Nov) it fell over during a game.

This table is the same motion with every joint's offset from the standing pose
multiplied by SCALE. The policy still recognises it as its jump (same timing,
same shape) and follows it with less force. In the same simulation, at SCALE 0.6:
14 cm up, 8 degrees of tilt on a typical landing (11 at the 90th percentile),
no falls in 40 jumps, and none in 60 jump-then-squat runs, including robots with
weaker motors, more lag, a heavier head and a slippery floor.

pupper/references/jump.json is not changed: the assistant's jump trick still
uses the full one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINED = HERE.parent / "pupper" / "references" / "jump.json"
OUT = HERE / "references" / "jump_game.json"
SCALE = 0.6
# The policy's default pose (default_policy.json default_joint_pos), policy joint order.
STANDING = np.array([0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, 0.52])


def build(scale: float = SCALE) -> dict:
    trained = json.loads(TRAINED.read_text())
    table = STANDING + scale * (np.array(trained["table"]) - STANDING)
    return {
        "about": f"The game's jump: pupper/references/jump.json (the trained jump) with every joint's offset from "
                 f"the standing pose scaled by {scale}. Absolute joint angles in the policy's joint order. "
                 "Built by surfer/jump_reference.py; measured in sim/moves_sim.py.",
        "scale": scale,
        "playback_s": trained["playback_s"],
        "active_s": trained["active_s"],
        "cross_fade_s": trained["cross_fade_s"],
        "table": [[round(float(a), 5) for a in row] for row in table],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scale", type=float, default=SCALE, help="fraction of the trained jump (default %(default)s)")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 1.0:
        parser.error("--scale must be between 0.2 and 1.0")
    reference = build(args.scale)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(reference))
    print(f"wrote {OUT}: the trained jump at {args.scale:.2f}, {reference['playback_s']:.2f} s")


if __name__ == "__main__":
    main()
