# qwen-omni-desync

Teaching Omni-LLMs to detect **audio-visual desync** — correct audio, wrong *time*.

Omni models are time-blind: they don't notice when correct audio is shifted relative to
the video. This project probes that failure on [AV-SyncBench](https://arxiv.org/abs/2607.00726)
and fixes it by fine-tuning Qwen2.5-Omni on synthetic desync augmentations.

See [PLAN.md](PLAN.md) for the full plan, phases, and assets.

## Setup
```bash
bash setup.sh   # creates conda env `video_ai_research`, downloads model + benchmark
```
