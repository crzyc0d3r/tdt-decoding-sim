"""Mock joint network.

In a real transducer, the joint network combines the encoder output at the
current frame with the prediction-network state (token history) and produces a
distribution over the vocabulary plus blank. A TDT joint network additionally
produces an *independent* distribution over a small set of durations.

Here the joint network is an oracle over the synthetic ground-truth alignment:
given (frame index, number of tokens emitted so far) it returns the correct
next symbol, and — for TDT — a duration prediction. This isolates exactly what
the simulation measures: the number of strictly sequential decoder calls each
decoding strategy needs to produce the same transcript.

Every call increments a counter, because in production each call is a
sequential network invocation that cannot be batched or parallelized.
"""

from dataclasses import dataclass

import numpy as np

from audio_sim import Alignment

BLANK = 0


@dataclass
class JointOutput:
    token: int  # BLANK or a token id
    duration: int  # frames covered by this step (TDT only; RNN-T ignores it)


class MockJoint:
    """Oracle joint network with an optional TDT duration head.

    Args:
        alignment: ground-truth alignment for the utterance.
        max_duration: largest duration the TDT head can predict (the duration
            output space is {0, 1, ..., max_duration}).
        duration_accuracy: probability that the duration head predicts the
            full skip; otherwise it under-predicts (a conservative but safe
            error mode — under-prediction costs extra steps, never accuracy).
        seed: RNG seed.
    """

    def __init__(
        self,
        alignment: Alignment,
        max_duration: int = 4,
        duration_accuracy: float = 0.9,
        seed: int = 0,
    ):
        self.alignment = alignment
        self.max_duration = max_duration
        self.duration_accuracy = duration_accuracy
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        # Map: frame -> list of token ids emitted at that frame, in order.
        self.tokens_at_frame: dict = {}
        for f, tok in zip(alignment.token_frames, alignment.tokens):
            self.tokens_at_frame.setdefault(f, []).append(tok)

    def reset(self) -> None:
        self.calls = 0

    def _next_event_gap(self, frame: int) -> int:
        """Frames from `frame` (exclusive) to the next frame with a token,
        or to the end of the clip."""
        nxt = frame + 1
        while nxt < self.alignment.num_frames and nxt not in self.tokens_at_frame:
            nxt += 1
        return nxt - frame

    def __call__(self, frame: int, emitted_at_frame: int) -> JointOutput:
        """One sequential joint-network call.

        Args:
            frame: current frame index.
            emitted_at_frame: how many tokens have already been emitted at
                this frame (0 on first visit).
        """
        self.calls += 1
        toks = self.tokens_at_frame.get(frame, [])

        if emitted_at_frame < len(toks):
            token = toks[emitted_at_frame]
            # More tokens on this same frame? Then duration 0: emit and stay.
            if emitted_at_frame + 1 < len(toks):
                duration = 0
            else:
                duration = min(self._next_event_gap(frame), self.max_duration)
        else:
            token = BLANK
            # Blank must advance at least one frame or decoding would stall.
            duration = min(self._next_event_gap(frame), self.max_duration)
            duration = max(1, duration)

        # Imperfect duration head: sometimes under-predict the skip.
        if duration > 1 and self.rng.random() > self.duration_accuracy:
            duration = int(self.rng.integers(1, duration))

        return JointOutput(token=token, duration=duration)
