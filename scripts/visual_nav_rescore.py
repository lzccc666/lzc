"""Score a new independently exported ballot separately from the provisional labels."""

import csv
import sys
from pathlib import Path

from conceptgraph.navigation.visual_review import D, N, S, lines, read, run, save


def main():
    ballot = Path(sys.argv[1]).resolve()
    with ballot.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    labels = {(v["kind"], v["id"]): v["human_label"] for v in rows}
    expected = {("color", x["key"]) for x in read(D / "colors.json")} | {
        ("task", str(x["id"])) for x in read(D / "questions.json")
    }
    assert len(rows) == len(labels) and set(labels) == expected
    rep = N / (S + "replay3")
    colors = N / (S + "audit3") / "review_colors.csv"
    out = run("human_" + sys.argv[2], [ballot, rep / "extra.jsonl.gz", colors])
    with colors.open(encoding="utf-8-sig") as fp:
        pairs = [(labels["color", x["key"]], x["seen"]) for x in csv.DictReader(fp)]
    clear = [(gt, y) for gt, y in pairs if gt and gt != "unclear"]
    results = dict(
        unfilled=sum(not s for s in labels.values()),
        clear_colors=len(clear),
        known=sum(y != "unknown" for gt, y in clear),
        correct=sum(y == gt for gt, y in clear),
        arms=[],
    )
    for arm in range(3):
        items = [
            (labels["task", str(x["id"])], x["selected"])
            for x in lines(rep / "extra.jsonl.gz")
            if x["arm"] == arm
        ]
        pos = [(gt, y) for gt, y in items if gt.startswith(("track-", "sparse-"))]
        results["arms"].append(
            dict(
                arm=arm,
                positive=len(pos),
                correct=sum(gt == y for gt, y in pos),
                absent=sum(gt == "none" for gt, y in items),
                false_selection=sum(gt == "none" and bool(y) for gt, y in items),
            )
        )
    save(out / "summary.json", results)
    print(out, results)


if __name__ == "__main__":
    main()
