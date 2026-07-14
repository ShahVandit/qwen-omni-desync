"""Three controls that gate the fine-tune design. All reuse evaluate.py's scorer/pipeline.

1. --semantic : wrong-audio detection, equal-duration (tightens the 2/10 quick result).
   Claim at stake: "P(sync) is invariant to audio content."
2. --prompts  : same pairs under prompt variants that explicitly demand listening.
   Claim at stake: "...regardless of instruction." If a prompt makes audio matter, the
   485-pair probe must be re-run with it.
3. --silence  : offset pairs with the zero-padding trimmed from the perturbed audio.
   Claim at stake: "the advance-inversion (0.303) is the padding artifact, not a real
   temporal preference."

Usage: python controls.py --semantic --prompts --silence   (any subset; results to
results/controls_*.jsonl, one summary line each at the end)
"""

import argparse
import collections
import json
import random
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

import evaluate as E

RESULTS = Path(__file__).parent / "results"

PROMPTS = {
    "probe": E.QUESTION,  # the wording the 485-pair probe used
    "listen": ("Listen carefully to the audio track. Does the sound match the timing of "
               "the visible events in the video? Answer with exactly one word: Yes or No."),
    "explicit": ("First attend to the audio, then the video. Is the audio track the "
                 "correct one for this video, playing in time with it? "
                 "Answer with exactly one word: Yes or No."),
}


def rows():
    return [json.loads(l) for l in (E.SPLIT / "metadata.jsonl").open(encoding="utf-8") if l.strip()]


def wav_of(video: Path, out: Path) -> Path:
    E.ffmpeg(["-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", str(out)])
    return out


def clip(video: Path, wav: Path, secs: float, out: Path) -> Path:
    """Equal-length mux: BOTH streams hard-cut to `secs` regardless of their lengths."""
    E.ffmpeg(["-t", f"{secs:.4f}", "-i", str(video), "-t", f"{secs:.4f}", "-i", str(wav),
              "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", str(out)])
    return out


def semantic_control(scorer, tmp, n=50, seed=0):
    """Same video, own audio vs another category's audio; all clips cut to one length."""
    rng = random.Random(seed)
    byv = {}
    for r in rows():
        byv.setdefault(r["video_id"], r)
    vids = rng.sample(list(byv.values()), min(n * 2, len(byv)))

    out, correct, ties = [], 0, 0
    for i in range(0, len(vids) - 1, 2):
        a, b = vids[i], vids[i + 1]
        if a["category"] == b["category"]:
            continue
        va = E.SPLIT / a["original_video"]
        wa = wav_of(va, tmp / f"sem{i}a.wav")
        wb = wav_of(E.SPLIT / b["original_video"], tmp / f"sem{i}b.wav")
        secs = min(E.duration(va, "v:0"), E.duration(wa, "a:0"), E.duration(wb, "a:0"))
        s_own = scorer.score(clip(va, wa, secs, tmp / f"sem{i}_own.mp4"))
        s_wrong = scorer.score(clip(va, wb, secs, tmp / f"sem{i}_wrong.mp4"))
        d = s_own - s_wrong
        correct += d > 0
        ties += abs(d) < 0.005
        out.append({"control": "semantic", "video_id": a["video_id"],
                    "category": a["category"], "wrong_from": b["category"],
                    "s_own": s_own, "s_wrong": s_wrong})
        if len(out) >= n:
            break

    k = len(out)
    print(f"\n[semantic] wrong-audio detection, equal duration (n={k})")
    print(f"  pairwise accuracy : {correct}/{k} = {correct / k:.3f}   (a working detector: >>0.5)")
    print(f"  exact ties        : {ties}/{k} = {ties / k:.1%}   (audio-invariant answers)")
    return out


def prompt_control(scorer, tmp, n=25, seed=0):
    """Wrong-audio pairs again, under each prompt variant. Uses scorer.QUESTION swap."""
    rng = random.Random(seed)
    byv = {}
    for r in rows():
        byv.setdefault(r["video_id"], r)
    vids = rng.sample(list(byv.values()), min(n * 2, len(byv)))

    pairs = []
    for i in range(0, len(vids) - 1, 2):
        a, b = vids[i], vids[i + 1]
        if a["category"] == b["category"]:
            continue
        va = E.SPLIT / a["original_video"]
        wa = wav_of(va, tmp / f"pr{i}a.wav")
        wb = wav_of(E.SPLIT / b["original_video"], tmp / f"pr{i}b.wav")
        secs = min(E.duration(va, "v:0"), E.duration(wa, "a:0"), E.duration(wb, "a:0"))
        pairs.append((a, clip(va, wa, secs, tmp / f"pr{i}_own.mp4"),
                      clip(va, wb, secs, tmp / f"pr{i}_wrong.mp4")))
        if len(pairs) >= n:
            break

    out = []
    print(f"\n[prompts] same wrong-audio pairs under each prompt (n={len(pairs)})")
    orig_q = E.QUESTION
    for name, q in PROMPTS.items():
        E.QUESTION = q  # scorer reads the module global at call time
        correct = ties = 0
        for a, own, wrong in pairs:
            s_own, s_wrong = scorer.score(own), scorer.score(wrong)
            d = s_own - s_wrong
            correct += d > 0
            ties += abs(d) < 0.005
            out.append({"control": "prompt", "prompt": name, "video_id": a["video_id"],
                        "s_own": s_own, "s_wrong": s_wrong})
        print(f"  {name:<10} acc {correct}/{len(pairs)} = {correct / len(pairs):.3f}   "
              f"ties {ties / len(pairs):.1%}")
    E.QUESTION = orig_q
    return out


def silence_control(scorer, tmp, n=60, seed=0):
    """Offset pairs, padding trimmed: cut the shifted-in silence off the perturbed wav and
    the same amount off the original, so both conditions again differ in timing only.

    advance Xms  -> perturbed wav ENDS with X of silence  -> cut X off the END of both
    delay   Xms  -> perturbed wav STARTS with X of silence -> cut X off the START of both
    """
    rng = random.Random(seed)
    offs = [r for r in rows() if r["task_type"] == "temporal_challenge"
            and r["target_attribute"].startswith("audio_shift")]
    rng.shuffle(offs)

    out = []
    stats = collections.defaultdict(list)
    for r in offs:
        m = re.match(r"audio_shift: (advance|delay) (\d+)ms", r["target_attribute"])
        if not m:
            continue
        direction, ms = m.group(1), int(m.group(2))
        v = E.SPLIT / r["original_video"]
        pert_wav = E.SPLIT / r["edited_audio"]
        own_wav = wav_of(v, tmp / f"sil{len(out)}o.wav")
        shift = ms / 1000.0
        secs = min(E.duration(v, "v:0"), E.duration(pert_wav, "a:0")) - shift
        if secs <= 1.0:
            continue

        if direction == "delay":
            # silence at START of perturbed: skip it there; skip the same span in the
            # original so content windows match
            pert_c = tmp / f"sil{len(out)}p.wav"
            own_c = tmp / f"sil{len(out)}oc.wav"
            E.ffmpeg(["-ss", f"{shift:.3f}", "-i", str(pert_wav), "-t", f"{secs:.4f}",
                      "-acodec", "pcm_s16le", str(pert_c)])
            E.ffmpeg(["-ss", f"{shift:.3f}", "-i", str(own_wav), "-t", f"{secs:.4f}",
                      "-acodec", "pcm_s16le", str(own_c)])
        else:
            # silence at END of perturbed: -t already drops it; align original the same way
            pert_c = tmp / f"sil{len(out)}p.wav"
            own_c = tmp / f"sil{len(out)}oc.wav"
            E.ffmpeg(["-i", str(pert_wav), "-t", f"{secs:.4f}", "-acodec", "pcm_s16le", str(pert_c)])
            E.ffmpeg(["-i", str(own_wav), "-t", f"{secs:.4f}", "-acodec", "pcm_s16le", str(own_c)])

        s_own = scorer.score(clip(v, own_c, secs, tmp / f"sil{len(out)}_own.mp4"))
        s_pert = scorer.score(clip(v, pert_c, secs, tmp / f"sil{len(out)}_pert.mp4"))
        d = s_own - s_pert
        stats[direction].append(d)
        out.append({"control": "silence_trim", "sample_id": r["sample_id"],
                    "direction": direction, "ms": ms, "s_orig": s_own, "s_pert": s_pert})
        if len(out) >= n:
            break

    print(f"\n[silence] offset pairs with padding trimmed (n={len(out)})")
    print("  probe (padded) baseline: advance acc 0.303 margin -0.021 | delay acc 0.471")
    for direction in ("advance", "delay"):
        ds = stats[direction]
        if ds:
            acc = sum(d > 0 for d in ds) / len(ds)
            print(f"  {direction:<8} n={len(ds):<3} acc={acc:.3f}  margin={statistics.mean(ds):+.4f}")
    print("  -> if advance moved to ~chance / margin ~0: the inversion WAS the padding artifact")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--prompts", action="store_true")
    ap.add_argument("--silence", action="store_true")
    args = ap.parse_args()
    if not (args.semantic or args.prompts or args.silence):
        args.semantic = args.prompts = args.silence = True

    RESULTS.mkdir(exist_ok=True)
    scorer = E.SyncScorer()
    tmp = Path(tempfile.mkdtemp(prefix="controls_"))
    recs = []
    if args.semantic:
        recs += semantic_control(scorer, tmp)
    if args.prompts:
        recs += prompt_control(scorer, tmp)
    if args.silence:
        recs += silence_control(scorer, tmp)

    out = RESULTS / "controls.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"\nwrote {out} ({len(recs)} records)")


if __name__ == "__main__":
    main()
