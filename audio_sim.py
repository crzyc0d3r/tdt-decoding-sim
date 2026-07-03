"""Synthetic audio alignment generator.

Instead of real audio, we model the *output* of an ASR encoder: a sequence of
frames (one every 80 ms), each of which is either part of a speech segment
that should emit a token, or silence/padding that should emit a blank.

The generator produces a ground-truth alignment: a list of frame indices at
which tokens occur, plus the token ids themselves. Both decoders consume this
alignment through the mock joint network, so their outputs can be compared
exactly and their sequential step counts measured.
"""

from dataclasses import dataclass, field

import numpy as np

FRAME_MS = 80  # typical encoder output stride: one frame per 80 ms
FRAMES_PER_SECOND = 1000 // FRAME_MS  # 12.5 -> use 12 for simplicity? keep exact below


def frames_for_seconds(seconds: float) -> int:
    """Number of encoder frames for a clip of the given duration."""
    return int(round(seconds * 1000 / FRAME_MS))


@dataclass
class Alignment:
    """Ground-truth frame/token alignment for one synthetic utterance."""

    num_frames: int
    # token_frames[i] is the frame index at which tokens[i] is emitted.
    # Multiple tokens may share a frame index (fast speech).
    token_frames: list = field(default_factory=list)
    tokens: list = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def silence_ratio(self) -> float:
        """Fraction of frames that carry no token."""
        speech_frames = len(set(self.token_frames))
        return 1.0 - speech_frames / self.num_frames


def generate_alignment(
    seconds: float,
    silence_ratio: float,
    vocab_size: int = 1000,
    fast_speech_prob: float = 0.08,
    seed: int = 0,
) -> Alignment:
    """Create a synthetic utterance alignment.

    Args:
        seconds: clip length in seconds.
        silence_ratio: target fraction of frames with no token (pauses,
            hesitations, leading/trailing silence).
        vocab_size: size of the token vocabulary (token ids 1..vocab_size-1;
            id 0 is reserved for blank).
        fast_speech_prob: probability that a speech frame carries a second
            token (models several tokens aligned to one frame).
        seed: RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    num_frames = frames_for_seconds(seconds)
    num_speech_frames = max(1, int(round(num_frames * (1.0 - silence_ratio))))

    # Speech tends to come in contiguous bursts separated by pauses, not in
    # uniformly scattered frames. Build bursts until the speech budget is used.
    frame_is_speech = np.zeros(num_frames, dtype=bool)
    budget = num_speech_frames
    cursor = int(rng.integers(0, max(1, num_frames // 10)))
    while budget > 0 and cursor < num_frames:
        burst = int(rng.integers(3, 15))  # 0.24 s to 1.2 s of speech
        burst = min(burst, budget, num_frames - cursor)
        frame_is_speech[cursor : cursor + burst] = True
        budget -= burst
        pause = int(rng.integers(1, 12))  # up to ~1 s pause
        cursor += burst + pause

    token_frames: list = []
    tokens: list = []
    for f in np.flatnonzero(frame_is_speech):
        token_frames.append(int(f))
        tokens.append(int(rng.integers(1, vocab_size)))
        if rng.random() < fast_speech_prob:  # second token on the same frame
            token_frames.append(int(f))
            tokens.append(int(rng.integers(1, vocab_size)))

    return Alignment(num_frames=num_frames, token_frames=token_frames, tokens=tokens)
