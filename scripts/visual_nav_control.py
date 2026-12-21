"""Keep the exact same text, swap the pixels, then restore the original pixels."""

import fcntl
import sys

from conceptgraph.navigation.visual_review import (
    A,
    D,
    R,
    crop,
    read,
    run,
    save,
)
from scripts.visual_nav_infer import APPEARANCE, Vision, classify


def main():
    cat = read(D / "catalog.json")
    a, b = [
        cat[k]
        for k in (
            "scene-0324:2:CAM_FRONT:1535488461.112404:1",
            "scene-0324:2:CAM_FRONT:1535488461.112404:3",
        )
    ]
    bus = max(
        (o for o in read(D / "requests.json") if o["label"] == "bus"), key=lambda x: x["confidence"]
    )
    out = run(
        sys.argv[1],
        [D / "requests.json", A / "adapter_model.safetensors"],
        image_keys=[a["key"], b["key"], bus["key"]],
        color=APPEARANCE,
        category=classify(a),
    )
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        v = Vision()
        results = {}
        for test, objects, q, base in [
            ("color", [a, b, a], APPEARANCE, True),
            ("class", [a, bus, a], classify(a), False),
        ]:
            r = v.infer(list(map(crop, objects)), [q] * 3, base)
            results[test] = [dict(key=o["key"], answer=y) for o, y in zip(objects, r)]
            print(test, r)
        save(out / "control.json", results)


if __name__ == "__main__":
    main()
