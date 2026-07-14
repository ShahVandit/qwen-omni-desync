"""Phase 3 data acquisition: sharp-onset clips from VGGSound via yt-dlp.

Why VGGSound: public, category-labelled, 10s clips — and AV-SyncBench states it was
built from in-the-wild videos specifically to avoid overlap with VGGSound/AudioSet,
so training here cannot contaminate the benchmark.

Why sharp-onset only: the probe showed sync is only learnable where sound events have
visible causes (object_sound 0.609 vs ambient 0.347). Ambient/continuous classes are
excluded by keyword; they cannot teach temporal binding.

Usage:
    python curate.py --list-classes          # show what the filter selects, then exit
    python curate.py --n 1500                # download up to n clips to data/vggsound_clips
    python curate.py --n 1500 --resume       # skip already-downloaded ids

Expect heavy attrition (dead videos, region locks): over-request ~2x what you need.
"""

import argparse
import csv
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
CSV_URL = "https://raw.githubusercontent.com/hche11/VGGSound/master/data/vggsound.csv"
CSV_PATH = ROOT / "data" / "vggsound.csv"
CLIPS = ROOT / "data" / "vggsound_clips"

# Sharp-onset selection by label keyword. INCLUDE wins only if no EXCLUDE matches.
INCLUDE = [
    "drum", "guitar", "piano", "violin", "cello", "banjo", "ukulele", "accordion",
    "hammer", "knock", "chop", "tap", "clap", "slam", "smash", "whack", "punch",
    "basketball", "bounc", "ping pong", "billiard", "bowling",
    "speech", "shout", "yell", "laugh", "bark", "meow", "neigh", "moo", "crow",
    "typing", "keyboard", "typewriter", "scissors", "stapler",
    "door", "bell", "horn", "whistle", "firework", "gunshot", "cap gun",
    "splash", "dribbl", "skateboard", "golf", "tennis",
]
EXCLUDE = [
    "wind", "rain", "thunder", "stream", "waterfall", "ocean", "sea waves", "fire crackl",
    "engine", "idling", "motor", "driving", "highway", "traffic", "aircraft", "helicopter",
    "air condition", "vacuum", "white noise", "static", "hum", "buzz", "ambien",
    "crowd", "applaud",  # diffuse many-source sound, no single visible cause
]


def wanted(label: str) -> bool:
    l = label.lower()
    if any(k in l for k in EXCLUDE):
        return False
    return any(k in l for k in INCLUDE)


def load_rows():
    if not CSV_PATH.exists():
        print(f"downloading {CSV_URL}")
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CSV_URL, CSV_PATH)
    rows = []
    with CSV_PATH.open(encoding="utf-8") as fh:
        for ytid, start, label, split in csv.reader(fh):
            if split.strip() == "train" and wanted(label):
                rows.append((ytid.strip(), int(float(start)), label.strip()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--list-classes", action="store_true")
    args = ap.parse_args()

    rows = load_rows()
    labels = sorted({r[2] for r in rows})
    print(f"selected {len(rows)} candidate clips across {len(labels)} classes")
    if args.list_classes:
        for l in labels:
            print(f"  {l}")
        return

    CLIPS.mkdir(parents=True, exist_ok=True)
    have = {p.stem.rsplit("_", 1)[0] for p in CLIPS.glob("*.mp4")} if args.resume else set()

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    ok = fail = 0
    log = (ROOT / "data" / "curate_log.csv").open("a", encoding="utf-8")
    for ytid, start, label in rows:
        if ok >= args.n:
            break
        if ytid in have:
            ok += 1
            continue
        out = CLIPS / f"{ytid}_{start}.mp4"
        # 360p is plenty: the model sees ~224px anyway. Section download avoids
        # pulling whole videos. -N 4 parallel fragments.
        cmd = ["yt-dlp", f"https://www.youtube.com/watch?v={ytid}",
               "--download-sections", f"*{start}-{start + 10}",
               "-f", "bv*[height<=360]+ba/b[height<=360]",
               "--remux-video", "mp4", "-N", "4",
               "--no-playlist", "--quiet", "--no-warnings",
               "-o", str(out)]
        try:
            subprocess.run(cmd, check=True, timeout=120,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if out.exists() and out.stat().st_size > 50_000:
                ok += 1
                log.write(f"{ytid},{start},ok,{label}\n")
            else:
                out.unlink(missing_ok=True)
                fail += 1
                log.write(f"{ytid},{start},empty,{label}\n")
        except Exception:                                  # noqa: BLE001
            out.unlink(missing_ok=True)
            fail += 1
            log.write(f"{ytid},{start},fail,{label}\n")
        log.flush()
        if (ok + fail) % 25 == 0:
            print(f"  ok {ok}  failed {fail}  ({ok / max(ok + fail, 1):.0%} yield)")

    print(f"\ndone: {ok} clips in {CLIPS}  ({fail} failures)")
    if ok < args.n:
        print("yield fell short — re-run with a different --seed to draw more candidates")


if __name__ == "__main__":
    main()
