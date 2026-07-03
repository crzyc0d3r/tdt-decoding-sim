"""Benchmark: RNN-T vs TDT greedy decoding on synthetic utterances.

Sweeps clip length and silence ratio, decodes each utterance with both
strategies, verifies the transcripts are identical, and reports the number of
sequential joint-network calls plus the resulting speedup.

Run:
    python benchmark.py
"""

import argparse

from audio_sim import generate_alignment
from joint_network import MockJoint
from rnnt_decoder import decode_rnnt
from tdt_decoder import decode_tdt

CLIP_SECONDS = [10, 30, 60]
SILENCE_RATIOS = [0.3, 0.5, 0.7]


def run(max_duration: int, duration_accuracy: float, seed: int) -> None:
    header = (
        f"{'clip':>6} {'silence':>8} {'frames':>7} {'tokens':>7} "
        f"{'RNN-T steps':>12} {'TDT steps':>10} {'speedup':>8} {'match':>6}"
    )
    print(f"TDT duration head: values 0..{max_duration}, "
          f"accuracy {duration_accuracy:.0%}\n")
    print(header)
    print("-" * len(header))

    speedups = []
    for seconds in CLIP_SECONDS:
        for silence in SILENCE_RATIOS:
            align = generate_alignment(seconds, silence, seed=seed)
            joint = MockJoint(
                align,
                max_duration=max_duration,
                duration_accuracy=duration_accuracy,
                seed=seed,
            )
            rnnt = decode_rnnt(joint)
            tdt = decode_tdt(joint)

            match = rnnt.tokens == tdt.tokens
            if not match:
                raise AssertionError(
                    "TDT transcript diverged from RNN-T — decoding bug"
                )
            speedup = rnnt.steps / tdt.steps
            speedups.append(speedup)
            print(
                f"{seconds:>5}s {align.silence_ratio:>7.0%} "
                f"{align.num_frames:>7} {align.num_tokens:>7} "
                f"{rnnt.steps:>12} {tdt.steps:>10} {speedup:>7.2f}x "
                f"{'yes' if match else 'NO':>6}"
            )

    print("-" * len(header))
    print(f"mean speedup: {sum(speedups) / len(speedups):.2f}x  "
          f"(identical transcripts in every run)")
    print(
        "\nNote how the speedup grows with clip length and silence ratio: "
        "the duration head\nsaves exactly the sequential blank-confirmation "
        "steps that dominate long, pause-heavy audio."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-duration", type=int, default=4,
                        help="largest duration the TDT head can predict")
    parser.add_argument("--duration-accuracy", type=float, default=0.9,
                        help="probability the duration head predicts the full skip")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.max_duration, args.duration_accuracy, args.seed)
