"""Phase 1 probe: evaluate Qwen2.5-Omni on AV-SyncBench's temporal challenge.

Implements AV-SyncBench's pairwise protocol (the authors released no eval code) adapted
to a text-output LLM. Paper: arXiv 2607.00726.

PROTOCOL (paper 2.3)
    "a prediction is considered correct if the original audio-video pair receives a higher
     synchronization score than its perturbed counterpart"
    Reported as binary accuracy. Chance = 0.5.

SCORING
    The paper scores contrastive models by mean diagonal cosine similarity, but scores
    offset-classification models by p(delta=0) -- a probability pulled from the model's
    output distribution. We do the same for an LLM: ask a yes/no sync question and read
        score = P(Yes) / (P(Yes) + P(No))
    from the logits of the first answer token. One forward pass, no decoding.

    Pairwise comparison is what makes this work. Qwen is heavily yes-biased (it scores
    ~0.6 "in sync" on everything, including blatantly broken audio), so absolute accuracy
    would measure the bias. Comparing two audio tracks over the SAME video cancels it.

TWO CONFOUNDS, BOTH NEUTRALISED (see build_pair)
    1. Duration. Speed edits change audio length. The paper truncates "all tracks to the
       shortest length" -- but that must apply to BOTH conditions, or the perturbed clip
       is a shorter video and the model can spot the truncation instead of the desync.
    2. Encoding. The dataset ships no unperturbed reference wav, so "original" would be
       pristine AAC while "perturbed" is a wav we re-encode. Measured: re-encoding alone
       moves the score up to +0.029 -- as large as the perturbation effect itself. Both
       conditions therefore go through an identical extract -> wav -> AAC -> mux path.

Usage:
    python evaluate.py --n 600            # stratified sample, ~1-2h
    python evaluate.py --n 0              # full split (36,925 pairs; many hours)
    python evaluate.py --n 600 --resume   # continue an interrupted run
"""

import argparse
import collections
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-Omni-3B"
SPLIT = ROOT / "data" / "AVSyncBench" / "AV_SyncBench" / "hf_temporal_challenge"
RESULTS = ROOT / "results"

# Spatial resolution only. fps stays at qwen-omni-utils' 2.0 default because the temporal
# sampling rate is the object of study (Phase 2), and at full resolution the vision encoder
# OOMs -- ~77k patches asks for a 52 GB attention tensor on a 16 GB card.
MIN_PIXELS, MAX_PIXELS = 16 * 28 * 28, 64 * 28 * 28

QUESTION = (
    "Is the audio in this video synchronized with the video? "
    "Answer with exactly one word: Yes or No."
)


# --------------------------------------------------------------------------- media

def ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def duration(path: Path, stream: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream,
         "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    return float(out[0]) if out and out[0] not in ("", "N/A") else 0.0


def build_pair(video: Path, edited_audio: Path, tmp: Path, stem: str):
    """Return (original_clip, perturbed_clip): same video content, audio differs only.

    Both clips are cut to L = min(video, edited_audio) and both audio tracks are written
    through the same wav -> AAC path, so duration and codec artifacts are common-mode and
    cancel under the pairwise comparison.
    """
    L = min(duration(video, "v:0"), duration(edited_audio, "a:0"))

    orig_wav = tmp / f"{stem}_o.wav"
    ffmpeg(["-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", str(orig_wav)])

    out = []
    for tag, wav in (("orig", orig_wav), ("pert", edited_audio)):
        clip = tmp / f"{stem}_{tag}.mp4"
        ffmpeg(["-t", f"{L:.4f}", "-i", str(video),
                "-t", f"{L:.4f}", "-i", str(wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", str(clip)])
        out.append(clip)
    return out[0], out[1]


# --------------------------------------------------------------------------- model

class SyncScorer:
    def __init__(self):
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0",
            enable_audio_output=False,   # skip the speech "talker"; we only read logits
            attn_implementation="sdpa",  # flash-attn does not build on Windows
        )
        self.model.eval()
        self.proc = Qwen2_5OmniProcessor.from_pretrained(MODEL_DIR)
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no")]

    @torch.no_grad()
    def score(self, clip: Path) -> float:
        conv = [{"role": "user", "content": [
            {"type": "video", "video": str(clip),
             "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
            {"type": "text", "text": QUESTION},
        ]}]
        text = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        # use_audio_in_video=True is essential: only then does Qwen interleave audio and
        # video tokens by timestamp (TMRoPE). Passing audio as a separate block would
        # destroy the cross-modal temporal binding this benchmark exists to measure.
        audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
        inputs = self.proc(text=text, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=True
                           ).to(self.model.device, self.model.dtype)
        # forward() lives on .thinker; the top-level Omni class only implements generate().
        logits = self.model.thinker(**inputs, use_audio_in_video=True).logits[0, -1].float()
        p = torch.softmax(logits, dim=-1)
        py, pn = p[self.yes].sum().item(), p[self.no].sum().item()
        return py / (py + pn + 1e-9)


# --------------------------------------------------------------------------- sampling

def parse_setting(ta: str):
    """(task, level) matching the paper's Table 2 rows, so results line up with baselines."""
    if (m := re.match(r"audio_shift: (\w+) (\d+)ms", ta)):
        return "global_offset", f"{m.group(2)}ms"
    if (m := re.match(r"audio_speed: ([\d.]+)x", ta)):
        return "global_speed", f"{float(m.group(1)):.2f}x"
    if (m := re.search(r"level=(L\d)", ta)):
        return "local_jitter", m.group(1)
    return "unknown", "unknown"


def stratify(rows, n, seed=0):
    """Even split across every (task, level) cell -- the paper reports per-level accuracy,
    and Phase 2's frame-rate analysis needs magnitude buckets to be populated."""
    if n <= 0:
        return rows
    cells = collections.defaultdict(list)
    for r in rows:
        cells[parse_setting(r["target_attribute"])].append(r)
    rng = random.Random(seed)
    per = max(1, n // len(cells))
    picked = []
    for key in sorted(cells):
        pool = cells[key]
        rng.shuffle(pool)
        picked.extend(pool[:per])
    rng.shuffle(picked)
    return picked


# --------------------------------------------------------------------------- report

def report(records):
    by = collections.defaultdict(list)
    for r in records:
        by[(r["task"], r["level"])].append(r["correct"])
        by[(r["task"], "OVERALL")].append(r["correct"])
    by[("ALL", "OVERALL")] = [r["correct"] for r in records]

    # Published baselines (paper Table 2) for the tasks we can compare against.
    ref = {"global_offset": ("Synchformer", 0.583),
           "local_jitter": ("CAV-MAE", 0.768),
           "global_speed": ("SparseSync", 0.707)}

    print(f"\n{'=' * 60}")
    print(f"{'setting':<28}{'n':>6}{'accuracy':>12}")
    print("-" * 60)
    for task in ("global_offset", "local_jitter", "global_speed"):
        levels = sorted(k[1] for k in by if k[0] == task and k[1] != "OVERALL")
        for lv in levels:
            v = by[(task, lv)]
            print(f"  {task}/{lv:<16}{len(v):>6}{sum(v) / len(v):>12.3f}")
        v = by[(task, "OVERALL")]
        best, acc = ref[task]
        print(f"  {task + ' OVERALL':<26}{len(v):>6}{sum(v) / len(v):>12.3f}"
              f"   (best specialist: {best} {acc:.3f})")
        print()
    v = by[("ALL", "OVERALL")]
    print("-" * 60)
    print(f"{'TEMPORAL OVERALL':<28}{len(v):>6}{sum(v) / len(v):>12.3f}    chance = 0.500")
    print("=" * 60)

    mo = sum(r["s_orig"] for r in records) / len(records)
    mp = sum(r["s_pert"] for r in records) / len(records)
    print(f"\nmean P(sync): original {mo:.3f} | perturbed {mp:.3f} | delta {mo - mp:+.4f}")
    print("(both far above 0.5 -> the model is yes-biased; pairwise comparison cancels it)")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="pairs to evaluate; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"probe_n{args.n}_seed{args.seed}.jsonl"

    rows = [json.loads(l) for l in SPLIT.joinpath("metadata.jsonl").open(encoding="utf-8") if l.strip()]
    picked = stratify(rows, args.n, args.seed)

    done = set()
    if args.resume and out_path.exists():
        done = {json.loads(l)["sample_id"] for l in out_path.open(encoding="utf-8") if l.strip()}
        print(f"resuming: {len(done)} already scored")
    todo = [r for r in picked if r["sample_id"] not in done]

    print(f"pairs: {len(todo)} to score (of {len(picked)} selected, {len(rows)} available)")
    if not todo and not done:
        sys.exit("nothing to do")

    scorer = SyncScorer()
    tmp = Path(tempfile.mkdtemp(prefix="avsync_"))
    t0 = time.time()

    with out_path.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo, 1):
            task, level = parse_setting(r["target_attribute"])
            try:
                orig, pert = build_pair(SPLIT / r["original_video"],
                                        SPLIT / r["edited_audio"], tmp, r["sample_id"])
                s_o, s_p = scorer.score(orig), scorer.score(pert)
            except Exception as e:                        # noqa: BLE001
                print(f"  [skip] {r['sample_id']}: {type(e).__name__}: {e}")
                continue
            finally:
                # Best-effort only. On Windows the video reader can still hold a handle
                # (WinError 32); a failed delete must never discard a scored pair. The
                # leak is bounded: files linger until the reader's handle is GC'd, and
                # the whole tmp dir dies with the run.
                for f in (tmp / f"{r['sample_id']}_orig.mp4",
                          tmp / f"{r['sample_id']}_pert.mp4",
                          tmp / f"{r['sample_id']}_o.wav"):
                    try:
                        f.unlink(missing_ok=True)
                    except OSError:
                        pass

            rec = {"sample_id": r["sample_id"], "video_id": r["video_id"],
                   "task": task, "level": level, "category": r["category"],
                   "target_attribute": r["target_attribute"],
                   "s_orig": s_o, "s_pert": s_p, "correct": int(s_o > s_p)}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                print(f"  {i}/{len(todo)}  {el / i:.1f}s/pair  eta {eta / 60:.0f}m")

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    report(records)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
