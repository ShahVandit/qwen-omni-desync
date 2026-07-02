# Phase 3 — Fine-tune Design (grounded in probe results)

Every choice below cites the probe (results/probe_n500_seed0.jsonl, n≈300 interim; regenerate
with `python analyze.py` when the full run lands). Numbers in brackets are measured, not assumed.

## What the probe says is broken

1. **Global offset is inverted, not just failed** [acc 0.375 overall; *advance* 0.263 with
   margin −0.028, delay ~chance]. The model systematically prefers audio-advanced clips over
   the true pair. A directional error is trainable signal — but first it must be *diagnosed*
   (see silence-artifact check below), or we risk training against an artifact.
2. **The representation carries almost no sync information** [32.9% of pairs score within
   ±0.005 — literally indistinguishable; median margin +0.0000]. This is not a calibration
   problem at the answer layer; the model must be taught to *extract* the signal.
3. **No magnitude gradient on offsets** [0.25→0.50 flat across 50→500 ms, vs specialists
   0.52→0.66]. Consistent with the 2 fps frame-period ceiling (500 ms/frame).
4. **Jitter/speed are weakly above chance** [0.609 / 0.575] — plausibly from audible
   artifacts, not cross-modal binding.
5. **Ambient content is untrainable** [continuous_environment_sound 0.241; sharp-onset
   categories action 0.64 / object_sound 0.62 do best]. Sync is only defined where sound
   events have visible causes.
6. **Yes-bias is uniform** [mean P(sync): 0.662 original vs 0.660 perturbed].

## Pre-training gate: the silence-artifact check

The benchmark constructs shifts with zero-padding → advanced clips end in silence, delayed
clips start with it. The advance/delay asymmetry [0.263 vs 0.458] may be the model reacting
to silence position rather than misalignment. **Before building any training data**: score
~50 advance pairs with the padding trimmed off. If the asymmetry vanishes, the model's
"inversion" is artifact-sniffing — which changes the training story from "unlearn a wrong
preference" to "there is no preference at all," and strengthens the case for artifact-free
training construction below.

## Training data recipe

**Source clips — NOT AV-SyncBench** (its 2,676 videos are the exam; disjointness is the
entire basis of the transfer claim). VGGSound via yt-dlp, filtered to sharp-onset classes
(impacts, tools, instruments-with-attack, speech). Exclude ambient/continuous classes
[probe: 0.241 — no learnable signal]. Target ~3–5k clips of 5–10 s; expect dead-link
attrition, so over-pull IDs.

**Perturbation construction — shift-then-crop, never zero-pad.** Shift the audio, then crop
BOTH streams to the overlapping window, so neither condition contains silence tells or
duration differences. This is the single most important data-engineering decision: with
zero-padding the model can pass by learning "silence at the end = No", which is plausibly
what it already does. (Same lesson as the eval harness: the -shortest bug and the AAC
re-encode asymmetry were both silent artifact channels; training data gets the same
symmetric treatment, and a null control to prove it.)

**Perturbation types & the held-out-task defense:**
- TRAIN: global offset (both directions, balanced 50/50) + speed (0.8–1.25x).
- HOLD OUT: local jitter entirely. If jitter accuracy improves without jitter training,
  the gain is temporal-binding transfer, not perturbation-recipe memorization. This is the
  cheap insurance against "you taught to the test."

**Offset magnitudes — respect the physics.** At 2 fps, sub-250 ms is likely invisible
[probe: 50–200 ms all ≤ 0.41 with negative margins]. Weight training toward 300 ms–3 s,
log-uniform. Sub-frame offsets teach noise. Phase 2's curve on the full run sets the exact
floor; revisit this parameter then.

**Label format — two tasks, balanced:**
1. Binary, exactly matching the probe question ("Is the audio synchronized...? Yes/No"),
   50/50 Yes/No [attacks the 0.662-everywhere yes-bias, and keeps the Phase 4 delta
   attributable: same question at train and eval].
2. Auxiliary direction question ("Does the audio lead or lag the video?") on desynced clips
   only — forces directional temporal reasoning instead of binary pattern-matching
   [motivated by the advance/delay asymmetry].

## Training configuration

- **LoRA via ms-swift** (`bash setup.sh --later` fetches it) on Qwen2.5-Omni-3B.
- **Tune the thinker only; freeze audio & vision encoders and the talker.** The signal
  exists in the interleaved (TMRoPE) token stream; the cheapest hypothesis is that the
  thinker never learned to *use* it. Freezing encoders also protects general perception
  (Phase 5's no-degradation table) and fits 16 GB.
- Input budget as in the probe: 2 fps (fixed — object of study), ≤64 tokens/frame,
  audio 16 kHz. Clips ≤10 s.
- Start small: rank 16, a few epochs on ~10–20k samples (each clip yields multiple
  offset/speed variants; labels are free).

## Evaluation checkpoints (in order)

1. **Null control on training data**: model scores identical for the two conditions of an
   unperturbed pair through the training-data pipeline [harness precedent: 0.0000].
2. **Same probe, same seed** (`evaluate.py --n 500 --resume` on a fresh results file):
   the Phase 4 delta, per task/level. Success = offset accuracy moves 0.375 → meaningfully
   above 0.5; jitter (held out) moves too.
3. **No-degradation check**: a small general audio-visual QA set (e.g., a slice of an
   existing omni benchmark) before/after, to show the fix didn't lobotomize the model.

## Open items

- Silence-artifact check result (gates the offset story).
- Phase 2 frame-rate curve from the full probe run (sets the magnitude floor).
- VGGSound acquisition yield (dead links; budget an evening of yt-dlp).
- Whether 16 GB survives LoRA training at these input sizes; fallback is shorter clips,
  not lower fps.
