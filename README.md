# tdt-decoding-sim

A dependency-light simulation of why **Token-and-Duration Transducer (TDT)** decoding is
up to ~2.8x faster than classic **RNN-Transducer (RNN-T)** decoding for automatic speech
recognition — without changing the encoder, the prediction network, or the transcript.

## What this does and why

Production ASR decoders based on RNN-T process encoder output one frame (~80 ms of audio)
at a time. At each step, a joint network decides whether to emit a token or a *blank*; a
blank advances the frame counter by exactly one. Because each call depends on the previous
output, these calls are strictly sequential and cannot be parallelized — a 10-second clip
costs on the order of 125 sequential calls, and most of them are the model confirming that
a silent frame is, indeed, silent. The cost compounds linearly with audio length, so long,
pause-heavy audio (real conversations) is hit hardest.

TDT adds a second, *independent* output head to the joint network that predicts a
**duration**: how many frames the current step covers. Predicting duration 4 jumps the
frame counter past four frames the model already knows are blank, collapsing runs of
"still nothing" into a single step. Two rules keep decoding sound:

- a **blank must advance at least 1 frame** (otherwise decoding stalls on silence);
- a **token may have duration 0** (emit and stay — several tokens can align to one frame
  during fast speech).

The heads stay independent rather than forming a joint token-and-duration distribution
because the combined output space (vocabulary size x number of durations, e.g.
1,000 x 8 = 8,000 classes) is harder to train and the extra precision rarely helps —
token identity and frame coverage are mostly unrelated.

This repo makes that argument measurable. It generates synthetic utterance alignments
with controllable length and silence ratio, runs both greedy decoding loops against the
same oracle joint network, verifies the transcripts are **identical**, and counts the
sequential joint-network calls each strategy needed. On silence-heavy clips the simulated
speedup lands in the same ~2-3x range reported for TDT models in the literature.

## Code map

| File | Responsibility |
|---|---|
| `audio_sim.py` | Generates synthetic ground-truth alignments: encoder frames (80 ms stride), speech bursts vs. pauses, tokens per frame, controllable silence ratio. |
| `joint_network.py` | `MockJoint` — an oracle joint network over the alignment. Returns the correct next symbol plus (for TDT) a duration prediction with configurable accuracy. Counts every sequential call. |
| `rnnt_decoder.py` | Classic greedy RNN-T loop: blank advances exactly one frame; a token stays on the frame. |
| `tdt_decoder.py` | Greedy TDT loop: same loop, but the frame counter advances by the predicted duration. |
| `benchmark.py` | Entry point. Sweeps clip lengths (10/30/60 s) and silence ratios (30/50/70 %), asserts transcript equality, prints step counts and speedups. |

How the pieces fit: `benchmark.py` asks `audio_sim.py` for an alignment, wraps it in a
`MockJoint`, and hands that joint to both decoder loops. The only difference between the
two loops is how far the frame counter moves per step — which is the entire point of TDT.

```mermaid
flowchart LR
    A[audio_sim.py<br/>synthetic alignment<br/>frames + token positions] --> J[joint_network.py<br/>MockJoint oracle<br/>token head + duration head]
    J --> R[rnnt_decoder.py<br/>blank advances 1 frame]
    J --> T[tdt_decoder.py<br/>advance by predicted duration]
    R --> B[benchmark.py<br/>equal transcripts?<br/>sequential steps + speedup]
    T --> B
```

## Run it

```bash
pip install -r requirements.txt
python benchmark.py
```

Options:

```bash
python benchmark.py --max-duration 8 --duration-accuracy 0.95 --seed 7
```

- `--max-duration` — largest skip the duration head can predict (output space `0..N`).
  Larger values help most on very silence-heavy audio.
- `--duration-accuracy` — probability the duration head predicts the full skip;
  mispredictions under-predict, which costs extra steps but never changes the transcript.

## What to look for in the output

- RNN-T steps ≈ frames + tokens, regardless of silence — it pays for every frame.
- TDT steps track the number of *events*, not frames, so the speedup grows with clip
  length and silence ratio.
- The `match` column is always `yes`: the duration head changes *when* the decoder looks,
  never *what* it hears.

## Limitations

This is a decoding-loop simulation, not a trained model: the joint network is an oracle
over a synthetic alignment, so it isolates sequential-step counts (the latency driver)
rather than reproducing WER/BLEU results. For the real thing, see the references below.

## References

- Speechmatics — [Token and Duration Transducer (TDT) explained](https://www.speechmatics.com/company/articles-and-news/token-duration-transducer-tdt-explained)
- Xu et al., *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (ICML 2023) — [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
- [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) — production TDT implementation and the `nvidia/parakeet-tdt` checkpoints on the [Hugging Face Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)
