"""Blind index for annotation. No Qwen outputs used."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from conceptgraph.navigation.visual_review import (
    D,
    M,
    R,
    crop,
    image_path,
    lines,
    read,
    save,
)


def main():
    g = read(D / "bindings.json")
    c = read(D / "catalog.json")
    choices = {}
    review = []
    ls = read(D / "logs.json")
    for scene, i, ks in read(D / "frames.json"):
        score = sum(min(180, c[k]["short"]) for k in ks if c[k]["frame"] == i)
        if scene not in choices or choices[scene][0] < score:
            choices[scene] = (score, i)
    for s, i in [
        ("scene-0394", 16),
        ("scene-0386", 6),
        ("scene-0252", 6),
        ("scene-0252", 8),
        ("scene-0248", 10),
    ]:
        choices[s + ":" + str(i)] = (1, i)
    seen = set()
    for name, (_, idx) in choices.items():
        scene = name.split(":")[0]
        k = f"{scene}:{idx}"
        if k in seen:
            continue
        seen.add(k)
        f = next(f for f in lines(M / scene / "frames.jsonl.xz") if f["frame_idx"] == idx)
        v = f["views"]["CAM_FRONT"]
        pose = np.array(v["camera_pose"])
        members = read(M / scene / "source_members.json")["members"]
        path = image_path(members[v["camera_token"]])
        members = []
        from conceptgraph.completion.nu_task_replay_20261125 import visible

        for n in f["methods"]["S2_6"]["nodes"]:
            if not visible(n["center_world_m"], v):
                continue
            entry = g[k][n["node_id"]]
            ev = entry["evidence"]
            xy = np.array(n["center_world_m"])[:2] - pose[:2, 3]
            members.append(
                dict(
                    id=n["node_id"],
                    category=n["category"],
                    d=round(float(np.linalg.norm(xy)), 2),
                    key=ev,
                    verified=n["motion_state"],
                    legacy=n["legacy_motion_state"],
                    xy=xy.tolist(),
                )
            )
        review.append(
            dict(frame=k, log=ls[scene], image=str(path), members=sorted(members, key=lambda x: x["d"]))
        )
    save(D / "blind.json", review)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    for st in range(0, len(review), 6):
        im = Image.new("RGB", (1450, 205 * min(6, len(review) - st)), "white")
        p = ImageDraw.Draw(im)
        for j, item in enumerate(review[st : st + 6]):
            y = j * 205
            full = Image.open(item["image"])
            full.thumbnail((320, 180))
            im.paste(full, (0, y + 20))
            p.text(
                (0, y),
                str(st + j) + " " + item["frame"] + " count " + str(len(item["members"])),
                fill="black",
                font=font,
            )
            for i, m in enumerate(item["members"][:9]):
                x = 325 + i * 125
                key = m["key"]
                p.text(
                    (x, y + 3), f"{i} {m['id'][0]}{int(m['id'][-6:])} {m['d']}", font=font, fill="black"
                )
                if not key:
                    continue
                pic = crop(c[key])
                pic.thumbnail((121, 148))
                im.paste(pic, (x, y + 23))
                p.text((x, y + 175), f"f{c[key]['frame']} {m['verified']}", font=font, fill="black")
        im.save(R / f"blind{st}.jpg", quality=94)


if __name__ == "__main__":
    main()
