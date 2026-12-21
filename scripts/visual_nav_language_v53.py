"""Replay the new spoken variants on the original language model."""

import fcntl
import sys
import time
import torch
from scripts.visual_nav_language import (
    AutoTokenizer,
    MODEL,
    generate,
    load_model,
    prompt,
)
from conceptgraph.navigation.visual_review import R, run, write

cases = [
    ("scene-0095:20", "靠近前面那辆货车。"),
    ("scene-0095:20", "靠近前面停着的那辆货车。"),
    ("scene-0324:2", "开到前面那辆灰车旁边。"),
    ("scene-0386:6", "停在前面那辆黑车旁边。"),
    ("scene-0386:6", "停在前面那辆红车旁边。"),
    ("scene-0095:20", "靠近前面那辆白车。"),
    ("scene-0095:20", "靠近前面正在行驶的那辆白车。"),
    ("scene-0095:20", "靠近前面停着的那辆白车。"),
]
if __name__ == "__main__":
    out = run(sys.argv[1], prompt=prompt, cases=cases, model=str(MODEL))
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock, (
        out / "outputs.jsonl"
    ).open("x") as fp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.manual_seed(17)
        tok = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True, padding_side="left"
        )
        model = load_model().eval()
        for i, (frame, text) in enumerate(cases):
            start = time.perf_counter()
            s = generate(model, tok, [prompt + text + " → "])[0]
            write(
                fp,
                dict(
                    id=i + 28,
                    frame=frame,
                    text=text,
                    output=s,
                    seconds=time.perf_counter() - start,
                ),
            )
            fp.flush()
