# Project Plan — Teaching Omni-LLMs to Detect Audio-Visual Desync

## One-line claim (the deliverable)
Omni models are **time-blind**: they don't notice when correct audio is misaligned in time with the video. Fine-tuning on synthetic desync data improves audio-visual synchronization understanding on AV-SyncBench by **X%**, without degrading general performance.

## Why this project
- **Documented gap:** AV-SyncBench (July 2026) and AVID (2026) show models fail at temporal audio-visual alignment. Both are *benchmark* papers — they document failure, nobody has published a *fix*.
- **Open slot:** AV-SyncBench evaluated only specialist models (Synchformer 0.583, chance 0.5). No omni-LLM has been evaluated, and no fine-tuning fix exists.
- **Company fit:** the buyer of this company's data is next-gen *general* video models. "Synthetic data that fixes a generalist's perceptual blind spot" is their product story. Hits spec bullets: data engineering to improve model performance, fine-tuning, evaluation, audio processing, PyTorch, multimodal.

## Wrong sound vs wrong time
- **Wrong sound (semantic mismatch)** = replace audio with unrelated audio. Already done: ACPO (2604.14129), AHA, "Teaching What Does Not Hear". **Do not build this.**
- **Wrong time (temporal desync)** = correct audio, shifted in time. **Our slot.** Requires genuine cross-modal temporal binding, which is the ability the benchmarks say is missing.

## Assets
| Asset | Role | Status |
|---|---|---|
| AV-SyncBench (ModelScope `coming245/AVSyncBench`) | the exam (test-only, never train) | downloading |
| Qwen2.5-Omni-3B | model under test | downloading, fits 4090 (~11GB LoRA) |
| ms-swift | LoRA finetuning harness | clone |
| Synchformer | specialist upper bound (comparison) | clone (later) |
| ffmpeg | make desync augmentations | install |
| VGGSound/AudioCaps clips | training-augmentation source (NOT benchmark) | decide after probe |

## AV-SyncBench facts
- 3,269 videos / 38,390 samples, in-the-wild, domains: Voice / Music / Sound.
- 5 tasks: 3 temporal (global offset, local jitter, global speed) + 2 semantic (timbre replacement).
- Perturbations: global offset 50–500ms; local jitter 30–700ms; speed 0.8–1.25x.
- Protocol: pairwise — original pair should score higher sync than perturbed pair.
- Eval code NOT released → we implement the pairwise protocol ourselves.

## Phases
**Phase 0 — Setup.** Run `setup.sh` (conda env `video_ai_research`, downloads, clones). Install CUDA-matched torch at probe start.

**Phase 1 — Probe (no training).** Evaluate Qwen2.5-Omni-3B on AV-SyncBench as-is.
- Adapt score-based pairwise protocol to a text-output LLM (first design decision).
- Report first omni-LLM numbers on the benchmark.
- Likely headline: near-chance on temporal tasks.

**Phase 2 — Frame-rate ceiling analysis (free, original).** Omni models sample ~2fps → 500ms/frame. Offsets below that are physically invisible. Analyze what offset a model at k fps *can* detect. Extend eval to a coarse 0.5–3s range where detection is possible. Preempts the obvious objection.

**Phase 3 — Fix (training).** Build desync training data from public clips (NOT AV-SyncBench) via ffmpeg offset/jitter/speed; labels free. LoRA fine-tune Qwen2.5-Omni-3B on ms-swift. Re-evaluate on untouched benchmark.

**Phase 4 — The X%.** Report Phase 3 − Phase 1 on the benchmark. Because the model never saw the benchmark in training, the gain demonstrates **transfer**, not memorization.

**Phase 5 — Comparison + writeup.** Table vs specialists (Synchformer). Show general-benchmark performance not degraded. README with the framing.

**Optional extension arm.** Run the *same* ffmpeg augmentation through Synchformer fine-tuning (shared infra). Even a negative result ("specialist didn't move, generalist did") is a finding.

## Key design decisions (pending)
1. **Score→text protocol:** benchmark assumes models output sync scores; LLM outputs text. How to elicit a comparable pairwise judgment. (Phase 1, first real decision — needs data inspection.)
2. **Augmentation source clips:** which public clip set feeds Phase 3. (Decide after probe.)

## Risks
- Offsets 50–500ms may be below omni frame resolution → Phase 2 exists to address this head-on.
- ModelScope may require free login for download.
- Fine-tune transfer could be weak → probe + frame-rate analysis are still standalone findings.

## Fallback options (verified, on disk)
- **Option 2:** specialist (Synchformer) fine-tune on same augmentations.
- **Option 3:** AVEL/ImageBind data curation — train CPSP AVEL on ImageBind-filtered (score ≥ 0.3) VGGSound vs full; measure AVEL accuracy delta. Join to ImageBind scores verified 95%.
