"""Greedy RNN-T decoding loop.

The classic transducer decode: one joint-network call per step. If the call
returns blank, advance exactly one frame; if it returns a token, append it and
stay on the same frame (the next call may emit another token there).

Every step is strictly sequential — the input of call N+1 depends on the
output of call N — which is why the number of calls, not the size of the
joint network, dominates decoding latency.
"""

from dataclasses import dataclass

from joint_network import BLANK, MockJoint


@dataclass
class DecodeResult:
    tokens: list
    steps: int


def decode_rnnt(joint: MockJoint) -> DecodeResult:
    joint.reset()
    num_frames = joint.alignment.num_frames
    tokens: list = []
    frame = 0
    emitted_here = 0

    while frame < num_frames:
        out = joint(frame, emitted_here)
        if out.token == BLANK:
            frame += 1          # advance exactly one frame
            emitted_here = 0
        else:
            tokens.append(out.token)
            emitted_here += 1   # stay on this frame

    return DecodeResult(tokens=tokens, steps=joint.calls)
