"""Phase 3 training data: desync augmentations over curated clips, artifact-free.

Every construction rule here traces to a probe/control finding (see FINETUNE_PLAN.md):

  SHIFT-THEN-CROP, NEVER PAD. The probe's only significant "signal" was the model
  reacting to zero-padded silence (advance 0.303 vs delay 0.471). Padding in training
  data would teach a silence detector and fake the benchmark gain. Offsets here are
  made by sliding the audio window against the video window -- no silence exists.

  SYNCED SAMPLES GET THE SAME TREATMENT. Positive (Yes) samples are also random
  window-crops, so "was cropped" cannot become the label cue. Both classes have the
  same duration distribution, same encode chain.

  OFFSETS 0.3-3.0s LOG-UNIFORM, BALANCED ADVANCE/DELAY. Sub-frame (<250ms at 2 fps)
  offsets are physically invisible and train noise; direction balance attacks the
  probe's directional artifact.

  SPEED 0.8-1.25x VIA atempo (tempo-only). Progressive drift is the cross-modal cue.

  JITTER IS DELIBERATELY ABSENT -- held out. If the fine-tuned model improves on the
  benchmark's jitter task anyway, that is transfer, not recipe memorization.

  FRAME-ACCURATE CUTS. Video is re-encoded (libx264) rather than stream-copied:
  -c:v copy snaps cuts to keyframes, which would inject its own timing error of the
  same magnitude as the labels we are teaching.

Output: data/train_clips/*.mp4 + data/train.jsonl (ms-swift messages format).

Usage:
    python augment.py --n 4000                 # ~4000 samples from curated clips
    python augment.py --n 200 --null-check     # also emit null pairs for a sanity pass
"""

import argparse
import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "data" / "vggsound_clips"
OUT = ROOT / "data" / "train_clips"
JSONL = ROOT / "data" / "train.jsonl"

Q_SYNC = ("Is the audio in this video synchronized with the video? "
          "Answer with exactly one word: Yes or No.")
Q_DIR = ("The audio in this video is out of sync. Does the audio play ahead of the "
         "video or behind it? Answer with exactly one word: Ahead or Behind.")

MIN_KEEP = 4.0   # seconds of usable A/V after cropping; shorter teaches too little


def ff(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args],
                   check=True, timeout=300)


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def cut(src: Path, v_start: float, a_start: float, dur: float, out: Path,
        atempo: float | None = None):
    """One clip: video window [v_start, +dur], audio window [a_start, +dur].
    v_start == a_start -> synced; otherwise offset by their difference. Video is
    re-encoded for frame-accurate cuts; audio path optionally tempo-scaled."""
    afilter = f"atempo={atempo}" if atempo else "anull"
    ff(["-ss", f"{v_start:.3f}", "-i", str(src),
        "-ss", f"{a_start:.3f}", "-i", str(src),
        "-map", "0:v:0", "-map", "1:a:0",
        "-t", f"{dur:.3f}",
        "-af", afilter,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-ar", "16000",
        str(out)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null-check", action="store_true",
                    help="emit 20 null pairs (same window twice) for a scorer sanity pass")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clips = sorted(SRC.glob("*.mp4"))
    if not clips:
        raise SystemExit(f"no clips in {SRC} — run curate.py first")
    print(f"source clips: {len(clips)}")

    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    made = 0
    i = 0
    while made < args.n:
        src = clips[i % len(clips)]
        i += 1
        L = duration(src)
        if L < MIN_KEEP + 0.5:
            continue

        # 50% sync so the Yes/No answer distribution is balanced (probe: model says
        # yes to everything at P~0.66; skewed labels would feed that bias).
        kind = rng.choices(["sync", "offset", "speed"], weights=[0.5, 0.25, 0.25])[0]
        stem = f"{src.stem}_{made}"
        out = OUT / f"{stem}.mp4"
        try:
            if kind == "sync":
                # Same crop machinery as the negatives: a random aligned window.
                s = min(math.exp(rng.uniform(math.log(0.3), math.log(3.0))), L - MIN_KEEP)
                start = rng.uniform(0, s)
                dur = L - s
                cut(src, start, start, dur, out)
                records.append({"messages": [
                    {"role": "user", "content": f"<video>{Q_SYNC}"},
                    {"role": "assistant", "content": "Yes"}],
                    "videos": [str(out)], "meta": {"kind": "sync"}})

            elif kind == "offset":
                s = min(math.exp(rng.uniform(math.log(0.3), math.log(3.0))), L - MIN_KEEP)
                dur = L - s
                direction = rng.choice(["advance", "delay"])
                # advance: audio window starts later in source -> audio content ahead
                v0, a0 = (0.0, s) if direction == "advance" else (s, 0.0)
                cut(src, v0, a0, dur, out)
                records.append({"messages": [
                    {"role": "user", "content": f"<video>{Q_SYNC}"},
                    {"role": "assistant", "content": "No"}],
                    "videos": [str(out)],
                    "meta": {"kind": "offset", "dir": direction, "shift_s": round(s, 3)}})
                # auxiliary direction question on the same clip, half the time
                if rng.random() < 0.5:
                    ans = "Ahead" if direction == "advance" else "Behind"
                    records.append({"messages": [
                        {"role": "user", "content": f"<video>{Q_DIR}"},
                        {"role": "assistant", "content": ans}],
                        "videos": [str(out)],
                        "meta": {"kind": "offset_dir", "dir": direction, "shift_s": round(s, 3)}})

            else:  # speed
                f = rng.choice([0.80, 0.83, 0.87, 0.91, 1.10, 1.15, 1.20, 1.25])
                dur = min(L, L * (1 / f)) - 0.2
                if dur < MIN_KEEP:
                    continue
                cut(src, 0.0, 0.0, dur, out, atempo=f)
                records.append({"messages": [
                    {"role": "user", "content": f"<video>{Q_SYNC}"},
                    {"role": "assistant", "content": "No"}],
                    "videos": [str(out)], "meta": {"kind": "speed", "factor": f}})

            made += 1
            if made % 100 == 0:
                print(f"  {made}/{args.n}")
        except Exception as e:                              # noqa: BLE001
            out.unlink(missing_ok=True)
            print(f"  [skip] {src.name}: {type(e).__name__}")

    if args.null_check:
        # 20 pairs of (same window, cut twice) -- a scorer must give identical scores.
        for j, src in enumerate(rng.sample(clips, min(20, len(clips)))):
            L = duration(src)
            if L < MIN_KEEP + 1:
                continue
            for tag in ("a", "b"):
                cut(src, 0.5, 0.5, L - 1.0, OUT / f"null{j}{tag}.mp4")
        print("null pairs written (null*a/null*b must score identically)")

    with JSONL.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    kinds = {}
    for r in records:
        kinds[r["meta"]["kind"]] = kinds.get(r["meta"]["kind"], 0) + 1
    print(f"\nwrote {len(records)} samples -> {JSONL}")
    print("  " + "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    yes = sum(1 for r in records if r["messages"][1]["content"] == "Yes")
    print(f"  Yes/No balance on sync question: {yes} / "
          f"{sum(1 for r in records if r['messages'][1]['content'] == 'No')}")


if __name__ == "__main__":
    main()
