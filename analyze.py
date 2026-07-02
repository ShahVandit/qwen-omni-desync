"""Analysis of probe results: what the failure looks like, and what the fine-tune must fix.

Reads a results JSONL from evaluate.py and reports the slices that drive Phase 3 design:
  - accuracy + score margin by task and perturbation level (the Table-2 comparison)
  - offset DIRECTION asymmetry (advance vs delay) -- the probe found advance inverted
  - frame-rate framing: which offsets are sub-frame-period at Qwen's 2 fps sampling
  - category breakdown (which content types carry learnable sync signal)
  - margin distribution (how much sync information the representation carries at all)

Usage: python analyze.py [results/probe_n500_seed0.jsonl]
"""

import collections
import json
import statistics
import sys
from pathlib import Path

FRAME_PERIOD_MS = 500  # Qwen2.5-Omni samples video at 2 fps -> one frame per 500 ms

# Paper Table 2 (arXiv 2607.00726), best specialist per row, for side-by-side.
SPECIALIST = {
    ("global_offset", "50ms"): 0.518, ("global_offset", "100ms"): 0.541,
    ("global_offset", "200ms"): 0.582, ("global_offset", "300ms"): 0.622,
    ("global_offset", "500ms"): 0.662,
    ("local_jitter", "L1"): 0.729, ("local_jitter", "L2"): 0.806, ("local_jitter", "L3"): 0.832,
    ("global_speed", "0.80x"): 0.846, ("global_speed", "0.83x"): 0.847,
    ("global_speed", "0.87x"): 0.836, ("global_speed", "0.91x"): 0.795,
    ("global_speed", "0.95x"): 0.707, ("global_speed", "1.05x"): 0.681,
    ("global_speed", "1.10x"): 0.795, ("global_speed", "1.15x"): 0.846,
    ("global_speed", "1.20x"): 0.850, ("global_speed", "1.25x"): 0.848,
}


def acc(v):
    return sum(r["correct"] for r in v) / len(v)


def margin(v):
    return statistics.mean(r["s_orig"] - r["s_pert"] for r in v)


def level_key(task, lv):
    if task == "global_offset":
        return int(lv.replace("ms", ""))
    if task == "global_speed":
        return float(lv.replace("x", ""))
    return lv


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/probe_n500_seed0.jsonl")
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    print(f"{path.name}: {len(recs)} pairs\n")

    # ---------------- by task / level ----------------
    print("== accuracy by task and level (vs best specialist, paper Table 2) ==")
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["task"], r["level"])].append(r)
    for task in ("global_offset", "local_jitter", "global_speed"):
        levels = sorted({k[1] for k in by if k[0] == task}, key=lambda l: level_key(task, l))
        for lv in levels:
            v = by[(task, lv)]
            spec = SPECIALIST.get((task, lv))
            note = ""
            if task == "global_offset" and int(lv.replace("ms", "")) < FRAME_PERIOD_MS:
                note = "  <- sub-frame at 2 fps"
            print(f"  {task:<14} {lv:>6}  n={len(v):<4} acc={acc(v):.3f}  "
                  f"margin={margin(v):+.4f}  spec={spec:.3f}{note}")
        allv = [r for r in recs if r["task"] == task]
        print(f"  {task:<14} {'ALL':>6}  n={len(allv):<4} acc={acc(allv):.3f}\n")

    # ---------------- offset direction ----------------
    print("== global offset by direction ==")
    for d in ("advance", "delay"):
        v = [r for r in recs if r["task"] == "global_offset" and d in r["target_attribute"]]
        if v:
            print(f"  {d:<8} n={len(v):<4} acc={acc(v):.3f}  margin={margin(v):+.4f}")
    print("  (advance = audio earlier than video; zero-padded shifts put silence at the")
    print("   END of advanced clips and the START of delayed ones -- if these rows differ,")
    print("   the model may be reading silence position, not alignment)\n")

    # ---------------- speed direction ----------------
    print("== global speed by direction ==")
    for name, pred in (("slow <1x", lambda f: f < 1.0), ("fast >1x", lambda f: f > 1.0)):
        v = [r for r in recs if r["task"] == "global_speed"
             and pred(float(r["level"].replace("x", "")))]
        if v:
            print(f"  {name:<9} n={len(v):<4} acc={acc(v):.3f}  margin={margin(v):+.4f}")
    print()

    # ---------------- category ----------------
    print("== by category (all tasks pooled) ==")
    byc = collections.defaultdict(list)
    for r in recs:
        byc[r["category"]].append(r)
    for c, v in sorted(byc.items(), key=lambda kv: -acc(kv[1])):
        print(f"  {c:<30} n={len(v):<4} acc={acc(v):.3f}")
    print()

    # ---------------- margins ----------------
    print("== score margin distribution (s_orig - s_pert) ==")
    ms = sorted(r["s_orig"] - r["s_pert"] for r in recs)
    n = len(ms)
    tied = sum(1 for m in ms if abs(m) < 0.005)
    print(f"  mean {statistics.mean(ms):+.4f}   median {ms[n // 2]:+.4f}")
    print(f"  p10  {ms[n // 10]:+.4f}   p90    {ms[9 * n // 10]:+.4f}")
    print(f"  |margin| < 0.005: {tied}/{n} = {tied / n:.1%}  "
          f"(pairs the model scores as effectively identical)")

    so = statistics.mean(r["s_orig"] for r in recs)
    sp = statistics.mean(r["s_pert"] for r in recs)
    print(f"\n  mean P(sync): original {so:.3f} | perturbed {sp:.3f}  "
          f"(yes-bias: both well above 0.5)")


if __name__ == "__main__":
    main()
