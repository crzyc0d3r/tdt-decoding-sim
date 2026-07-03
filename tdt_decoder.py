"""Greedy TDT (Token-and-Duration Transducer) decoding loop.

Identical to the RNN-T loop with one change: each joint call also returns a
duration — how many frames this step covers — and the frame counter advances
by that amount instead of by the fixed 0-or-1 of RNN-T.

Rules implemented here (mirroring the TDT formulation):
- a token may have duration 0 (emit and stay, for fast speech where several
  tokens align to one frame);
- a blank must advance at least 1 frame, otherwise decoding would stall on
  silence;
- durations are capped at the size of the duration output space (e.g. 0..4).

The encoder and prediction network are untouched; the only architectural
change is the second (independent) output head on the joint network.
"""

from joint_network import BLANK, MockJoint
from rnnt_decoder import DecodeResult


def decode_tdt(joint: MockJoint) -> DecodeResult:
    joint.reset()
    num_frames = joint.alignment.num_frames
    tokens: list = []
    frame = 0
    emitted_here = 0

    while frame < num_frames:
        out = joint(frame, emitted_here)
        if out.token == BLANK:
            frame += max(1, out.duration)   # blank always advances >= 1
            emitted_here = 0
        else:
            tokens.append(out.token)
            if out.duration == 0:
                emitted_here += 1           # more tokens on this frame
            else:
                frame += out.duration       # jump past predicted blanks
                emitted_here = 0

    return DecodeResult(tokens=tokens, steps=joint.calls)
