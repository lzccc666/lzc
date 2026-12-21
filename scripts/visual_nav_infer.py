"""Batched, frozen visual model. The appearance pass receives only pixels."""

import argparse
import contextlib
import fcntl
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

from conceptgraph.completion.semantic_contract import build_completion_prompt
from conceptgraph.navigation.visual_review import (
    A,
    D,
    F,
    R,
    crop,
    lines,
    read,
    run,
    save,
    sha,
    write,
)
from conceptgraph.vlm.image_input import prepare_qwen_image
from conceptgraph.vlm.qnext_20261124 import MODEL, load_model
from conceptgraph.vlm.qnext_20261124 import __file__ as model_file

APPEARANCE = "What color is the main car in the center of the photo? Answer with one color word only."


def classify(meta):
    return build_completion_prompt(
        "object_attributes",
        dict(metadata=dict(detection_label=meta["label"], observation_count=1)),
        "completion_v3",
    )


class Vision:
    def __init__(self):
        torch.manual_seed(17)
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = load_model(A).eval()

    def infer(self, images, prompts, base=False):
        proc = self.processor
        images = [prepare_qwen_image(im, 448) for im in images]
        texts = [
            proc.apply_chat_template(
                [dict(role="user", content=[dict(type="image", image=im), dict(type="text", text=q)])],
                tokenize=False,
                add_generation_prompt=True,
            )
            for im, q in zip(images, prompts)
        ]
        x = proc(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode(), self.model.disable_adapter() if base else contextlib.nullcontext():
            y = self.model.generate(
                **x,
                max_new_tokens=18 if base else 96,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                use_cache=True
            )
        return proc.batch_decode(y[:, x.input_ids.shape[1] :], skip_special_tokens=True)


def baseline():
    excluded = set((D / "excluded.txt").read_text().split())
    for r in lines(F / "semantic_dataset/structured_supervision_002/validation.jsonl"):
        if r["task"] != "object_attributes" or r["scene_id"] in excluded:
            continue
        p = F / "semantic_dataset/structured_supervision_001/crops" / Path(r["crop_path"]).name
        assert sha(p) == r["crop_sha256"]
        yield dict(
            key=r["sample_id"],
            path=str(p),
            label=r["metadata"]["detection_label"],
            sha256=r["crop_sha256"],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("mode", choices=["baseline", "class", "appearance", "body"])
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--manifest", default="requests.json")
    a = ap.parse_args()
    hist = a.mode == "baseline"
    base = a.mode in ("appearance", "body")
    req = list(baseline()) if hist else read(D / a.manifest)
    if hist:
        assert len(req) == 140
    paths = [
        A / "adapter_model.safetensors",
        A / "adapter_config.json",
        Path(model_file),
        D / "excluded.txt" if hist else D / a.manifest,
    ]
    out = run(
        a.name,
        paths,
        model=str(MODEL),
        adapter=None if base else str(A),
        device=torch.cuda.get_device_name(),
        mode=a.mode,
        batch=a.batch,
        appearance=APPEARANCE,
        profile="completion_v3",
    )
    save(out / "requests.json", req)
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock, (
        out / "outputs.jsonl"
    ).open("x") as fp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = Vision()
        for i in range(0, len(req), a.batch):
            batch = req[i : i + a.batch]
            start = time.perf_counter()
            images = [Image.open(o["path"]).convert("RGB") if hist else crop(o) for o in batch]
            qs = [
                (
                    read(D / "policy.json")["body_prompt"]
                    if a.mode == "body"
                    else APPEARANCE if base else classify(o)
                )
                for o in batch
            ]
            answers = model.infer(images, qs, base)
            dt = time.perf_counter() - start
            for o, y in zip(batch, answers, strict=True):
                write(fp, dict(key=o["key"], output=y, batch_start=i, batch_n=len(batch), batch_s=dt))
            fp.flush()
            if i % 50 == 0:
                print(i, len(req), round(dt, 3), answers[0][:65], flush=True)


if __name__ == "__main__":
    main()
