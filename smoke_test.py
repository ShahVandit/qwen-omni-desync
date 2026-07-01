"""Smoke test: load Qwen2.5-Omni-3B, run one real AV-SyncBench clip, report peak VRAM.

The point is the VRAM number, not the answer. Qwen's published minimum for 3B/BF16 is
18.38 GB at 15s video -- above this card's 16 GB -- and that figure assumes FlashAttention,
which we don't have on Windows. The benchmark's clips are shorter (max 12.6s, median 9.6s),
so this should fit, but "should" is why we measure. We pick the LONGEST clip: if the worst
case fits, everything does.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-Omni-3B"
SPLIT = ROOT / "data" / "AVSyncBench" / "AV_SyncBench" / "hf_temporal_challenge"


def vram(label):
    alloc = torch.cuda.memory_allocated() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"  [{label:<22}] current {alloc:5.2f} GB | peak {peak:5.2f} GB")
    return peak


def main():
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {torch.cuda.get_device_name(0)} ({total:.1f} GB)\n")

    # Worst case on purpose -- the longest clip is the one that might OOM.
    rows = [json.loads(l) for l in SPLIT.joinpath("metadata.jsonl").open(encoding="utf-8") if l.strip()]
    row = max(rows, key=lambda r: r["duration"])
    video = SPLIT / row["original_video"]
    print(f"clip     : {row['sample_id']}")
    print(f"duration : {row['duration']}s  (longest in split)")
    print(f"perturb  : {row['target_attribute'][:70]}\n")

    print("Loading model...")
    t0 = time.time()
    # enable_audio_output=False skips the speech "talker" entirely. We only need text
    # out, so those weights are pure VRAM waste.
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        enable_audio_output=False,
        attn_implementation="sdpa",  # no flash-attn on Windows; sdpa is the fallback
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_DIR)
    print(f"  loaded in {time.time() - t0:.0f}s")
    after_load = vram("after model load")

    # At defaults each frame gets up to VIDEO_MAX_TOKEN_NUM(768) * 28^2 = 602k pixels
    # = ~3072 raw patches. Times ~25 frames that is ~77k patches into the vision
    # encoder's attention, which OOMs by a mile (it asked for 52 GB in one tensor).
    #
    # We cut SPATIAL resolution, not fps. fps stays at the 2.0 default because the
    # temporal sampling rate is the thing under study -- Phase 2 is about the detection
    # floor it implies. Frame size is orthogonal to whether audio drift is noticeable.
    # min_pixels must come down too: its default floor (VIDEO_MIN_TOKEN_NUM=128 tokens)
    # sits above the cap we want, and smart_resize asserts max >= min.
    MIN_PIXELS = 16 * 28 * 28  # 16 merged tokens/frame floor
    MAX_PIXELS = 64 * 28 * 28  # 64 merged tokens/frame, ~224x224
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": str(video),
                    "min_pixels": MIN_PIXELS,
                    "max_pixels": MAX_PIXELS,
                },
                {"type": "text", "text": "Describe what happens in this video."},
            ],
        }
    ]

    print("\nRunning inference...")
    t0 = time.time()
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    # use_audio_in_video=True is the whole point: the audio track must reach the model,
    # otherwise there is no cross-modal signal to be desynced.
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=True,
    ).to(model.device, model.dtype)
    print(f"  video tensor : {tuple(videos[0].shape)}  (frames, C, H, W)")
    print(f"  audio samples: {len(audios[0])}")
    print(f"  sequence len : {inputs['input_ids'].shape[1]} tokens")
    vram("after preprocessing")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False, return_audio=False)

    reply = processor.batch_decode(
        out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
    print(f"  generated in {time.time() - t0:.0f}s")
    peak = vram("after generation")

    print(f"\nmodel said: {reply.strip()[:200]}")

    headroom = total - peak
    print(f"\n{'=' * 62}")
    print(f"PEAK VRAM : {peak:.2f} GB / {total:.1f} GB   (headroom {headroom:.2f} GB)")
    print(f"  weights : {after_load:.2f} GB")
    print(f"  activations: {peak - after_load:.2f} GB")
    if headroom < 1.0:
        print("VERDICT   : fits, but too tight for batching. Batch size stays 1.")
    else:
        print("VERDICT   : fits with room to spare.")
    print("=" * 62)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as e:
        print(f"\nOOM: {e}", file=sys.stderr)
        print("The 16 GB ceiling is real. Options: shorter clips, lower fps, or 4-bit.", file=sys.stderr)
        sys.exit(1)
