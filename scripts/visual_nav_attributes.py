"""Independent image labels from blind crop sheets and held-out attribute queries."""

from conceptgraph.navigation.visual_review import D, read, save

# Labels were read from blind sheets before opening per-crop predictions. ? marks uncertainty.
annotations = {
    0: "1:? 2:gray 3:? 4:?",
    1: "0:black 3:black",
    2: "0:? 1:brown 2:black",
    3: "0:gray 1:? 2:?",
    4: "0:? 1:? 2:?",
    5: "0:? 1:white",
    6: "0:gray 1:black",
    7: "0:gray 1:? 2:black",
    8: "0:gray 1:black 2:white 3:?",
    9: "0:gray",
    11: "0:black 1:black 2:gray",
    12: "0:gray 1:black 2:white 4:gray 5:? 6:black 8:? 10:gray 11:gray 12:gray 13:?",
    13: "0:? 1:gray 2:white 3:white 4:? 6:black 7:white",
    15: "1:white 3:gray 5:? 6:white",
    16: "0:black 1:gray 2:gray 3:white",
    18: "0:black 1:blue 2:gray",
    19: "0:? 1:red",
    20: "0:white 1:gray 2:? 3:white",
    21: "0:black 1:gray 2:gray 3:black 4:black 5:black 6:?",
    22: "0:black 1:white 2:white 3:white",
    23: "0:black",
    24: "0:black 1:black 3:gray 5:white 6:black 7:gray",
    25: "0:gray 3:white 5:black 6:? 7:gray",
}
# Frame index, natural utterance, expected member, target colour, anchor colour, relation, task.
tasks = [
    (6, "开到黑色小汽车旁边。", 1, "black", "", "", "target"),
    (6, "开到银灰色小汽车前面那辆车旁边。", 1, "", "gray", "front", "anchor"),
    (7, "到前面那辆灰色小汽车旁边去。", 0, "gray", "", "", "target"),
    (8, "开到前面那辆白色小汽车旁边。", 2, "white", "", "", "target"),
    (8, "去黑车左边那辆白车旁边。", 2, "white", "black", "left", "anchor"),
    (12, "靠近右边那辆黑车。", 1, "black", "", "", "target"),
    (12, "开到黑色小汽车左边最近的那辆车旁边。", 0, "", "black", "left", "anchor"),
    (13, "开到离我们最近的白色小汽车旁边。", 2, "white", "", "", "target"),
    (15, "开到前面那辆白色小汽车旁边。", 1, "white", "", "", "target"),
    (16, "去前面那辆白色小汽车旁边。", 3, "white", "", "", "target"),
    (16, "开到黑车右边的灰色小汽车旁边。", 1, "gray", "black", "right", "anchor"),
    (16, "开到前面那辆红色小汽车旁边。", None, "red", "", "", "absent"),
    (18, "靠近前面那辆蓝色小汽车。", 1, "blue", "", "", "target"),
    (18, "开到黑车右边那辆蓝车旁边。", 1, "blue", "black", "right", "anchor"),
    (18, "去白色小汽车旁边。", None, "white", "", "", "absent"),
    (19, "开到前面那辆红色小汽车旁边。", 1, "red", "", "", "target"),
    (20, "到前面那辆灰色小汽车旁边去。", 1, "gray", "", "", "target"),
    (20, "去白车左前方的灰车旁边。", 1, "gray", "white", "front_left", "anchor"),
    (21, "去最近的银灰色小汽车旁边。", 1, "gray", "", "", "target"),
    (22, "在前面停着的白车旁边停一下。", 2, "white", "", "", "park"),
    (22, "靠近前面那辆蓝色小汽车。", None, "blue", "", "", "absent"),
    (23, "在前面那辆停着的黑车旁边停一下。", 0, "black", "", "", "park"),
    (23, "开到红色小汽车旁边。", None, "red", "", "", "absent"),
    (24, "开到前面那辆白色小汽车旁边。", 5, "white", "", "", "target"),
    (25, "在前面停着的白车旁边停一下。", 3, "white", "", "", "park"),
    (25, "去灰车前面那辆白车旁边。", 3, "white", "gray", "front", "anchor"),
    (3, "靠近那辆蓝车。", None, "blue", "", "", "unclear"),
    (4, "开到前面那辆黑色小汽车旁边。", None, "black", "", "", "unclear"),
]


def main():
    blind = read(D / "blind.json")
    features = []
    questions = []
    answers = []

    def split(f):
        return (
            "development"
            if f["log"][:6]
            in ["bc41a4", "7e25a2", "343d98", "b05f28", "783683", "d31dc7", "f38ef5", "53cf9c", "d7fd2b"]
            else "heldout_log"
        )

    for i, labels in annotations.items():
        f = blind[i]
        for item in labels.split():
            j, label = item.split(":")
            node = f["members"][int(j)]
            if node["key"]:
                features.append(
                    dict(
                        key=node["key"],
                        frame=f["frame"],
                        id=node["id"],
                        label=label,
                        split=split(f),
                        source="blind visual reading by assistant; human review pending",
                    )
                )
    for idx, (i, text, j, col, anc, rel, kind) in enumerate(tasks):
        f = blind[i]
        node = f["members"][j] if j is not None else None
        questions.append(dict(id=idx, frame=f["frame"], text=text))
        answers.append(
            dict(
                id=idx,
                expected=node["id"] if node else None,
                color=col,
                anchor_color=anc,
                relation=rel,
                kind=kind,
                split=split(f),
                log=f["log"],
            )
        )
    save(D / "questions.json", questions)
    save(D / "answers.json", answers)
    save(D / "colors.json", features)
    dev = {r["key"] for r in features if r["split"] == "development"}
    save(D / "dev.json", [r for r in read(D / "requests.json") if r["key"] in dev])


if __name__ == "__main__":
    main()
