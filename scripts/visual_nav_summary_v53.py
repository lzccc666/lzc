"""Audit v53 traces and calculate board sensitivity from recorded stage durations."""

import csv
from collections import Counter
import numpy as np
from conceptgraph.navigation.visual_review import (
    P,
    N,
    S,
    D,
    B,
    R,
    lines,
    read,
    save,
    sha,
)

H = R.parent / "visual_navigation_20261221"


def folder(tag):
    return N / (S + tag)


def records(tag, name):
    return list(lines(folder(tag) / (name + ".jsonl.gz")))


def arm(rows, i):
    return [r for r in rows if r["arm"] == i]


q = records("v53queries2", "queries")
extra = records("v53queries2", "extra")
plans = records("v53routes3", "routes")
old = records("plan4", "routes")
follow = read(folder("follow1") / "follow.json")
answers = read(D / "answers.json")
totals = []
for i in range(3):
    rows = arm(q, i)
    assert len(rows) == 1944 and all(x["parsed"]["motion"] == "static" for x in rows)
    assert Counter(x["label"] for x in rows) == dict(
        positive=608, negative=1276, pending=60
    )
    pos = [r for r in rows if r["label"] == "positive"]
    counts = [
        sum(r["covered"] for r in pos),
        sum(r["correct"] for r in pos),
        sum(bool(r["selected"]) for r in rows if r["label"] == "negative"),
        sum(bool(r["selected"]) for r in rows if r["label"] == "pending"),
    ]
    assert counts == ([63, 62, 18, 0] if not i else [83, 81, 11, 0])
    xs = [x for x in arm(extra, i) if x["id"] < 28]
    assert len(xs) == 28
    color = Counter()
    for x in xs:
        a = answers[x["id"]]
        if a["expected"]:
            color["目标选对"] += int(a["expected"] == x["selected"])
        else:
            color[a["kind"] + "返回"] += int(bool(x["selected"]))
    assert color["目标选对"] == (17 if i == 2 else 9)
    runs = [x for x in arm(plans, i) if x["extra_id"] is None]
    assert len(runs) == 67 and all(x["requires_static"] for x in runs)
    success = [r for r in runs if r["predicted_rows"]]
    assert len(success) == 2 and all(r["correct_clear_near_route"] for r in success)
    totals.append(
        dict(
            组=i,
            入选选对误选待定=counts,
            颜色=color,
            轨迹=[(r["frame"], r["selected_node_id"]) for r in success],
        )
    )
oldmotion = Counter()
byid = {x["task_id"]: x for x in runs}
for x in arm(old, 0):
    if x["extra_id"] is None and x["predicted_rows"]:
        oldmotion[byid[x["task_id"]]["graph_motion"][x["selected_node_id"]]] += 1
assert oldmotion == dict(unknown=14, static=1)
bycase = {x["extra_id"]: x for x in arm(plans, 2) if x["extra_id"] is not None}
assert (
    bycase[31]["predicted_rows"] == read(N / B / "4.3.json")["result"]["predicted_rows"]
)
assert bycase[31]["correct_clear_near_route"] and not bycase[32]["predicted_rows"]
assert (
    arm(follow, 2)[0]["result"]["predicted_states"]
    == read(N / B / "4.6.json")["predicted_states"]
)
lookup = {(x["id"], x["arm"]): x for x in extra}
for i, pre, post in [
    (28, 29, 13),
    (29, None, None),
    (30, 28, 27),
    (31, 1, 1),
    (32, 1, None),
    (33, 8, 6),
    (34, 6, 6),
    (35, 16, None),
]:
    for j, v in ((0, pre), (2, post)):
        assert lookup[i, j]["selected"] == (f"track-{v:08d}" if v else None)
proof = list(
    csv.DictReader((folder("audit3") / "nodes.csv").open(encoding="utf-8-sig"))
)
truck = next(
    x for x in proof if x["frame"] == "scene-0095:20" and x["node"] == "track-00000013"
)
assert truck["before"] == "bus" and truck["after"] == truck["truth"] == "truck"
W = P / "paper/修订稿_v53"
check = {
    "组别": ["多帧类别", "类别复核", "类别复核和颜色筛选"],
    "结果": totals,
    "旧轨迹对应第三章状态": oldmotion,
    "图4.1a": truck,
    "图4.3逐状态一致": 113,
    "图4.6逐状态一致": 31,
    "v52原件指纹": {
        k: sha(W.with_name("修订稿_v52") / ("硕士论文初稿." + k))
        for k in ("pdf", "docx")
    },
}
save(W / "qa/实验及表格核验_v53.json", check)
save(H / "选点核验.json", check)
save(
    H / "逐例记录.json",
    dict(
        选点=[r for r in extra if r["id"] >= 28],
        停车=[bycase[31], bycase[32]],
        跟车=arm(follow, 2),
    ),
)
sync = read(folder("runtime1") / "summary.json")
async_data = read(folder("async2") / "summary.json")
rows = []


def add(title, n, t, p, gpu):
    row = [title, n, t, p]
    for bw in (200.0, 273.0):
        r = 716.864 / bw
        low = gpu * (1 + 0.5 * (r - 1)) + (t - gpu)
        high = gpu * r + 2 * (t - gpu)
        row.extend([low, high])
    rows.append(row)


def measured(title, seq, gpu=True):
    s = 1000 * np.array(list(seq))
    add(
        title,
        len(s),
        s.mean(),
        np.percentile(s, 95) if len(s) >= 10 else None,
        s.mean() if gpu else 0.0,
    )


for title, data, flag in [
    ("六相机建图", async_data, "False"),
    ("异步复核下新图可用", async_data, "True"),
    ("同步等待复核后新图可用", sync, "True"),
]:
    s = data[flag]
    m = s["total"]
    add(
        title,
        m["n"],
        m["mean_ms"],
        m["p95_ms"],
        m["mean_ms"] - s["projection_io"]["mean_ms"] - s["fusion"]["mean_ms"],
    )
for title, key in [
    ("单张类别复核", "single"),
    ("单张复核含适用属性", "with_attributes"),
]:
    m = sync[key]
    add(title, m["n"], m["mean_ms"], m["p95_ms"], m["mean_ms"])
add("原指令解析（预热后）", 69, 210.64, 221.70, 210.64)
measured(
    "外观指令解析（含首条）",
    (x["seconds"] for x in lines(folder("language1") / "outputs.jsonl")),
)
measured("可见节点选点（含状态条件）", (x["seconds"] for x in arm(q, 2)), False)
measured(
    "可见节点按外观选点",
    (x["selection_s"] for x in arm(extra, 2) if x["id"] < 28),
    False,
)
measured("生成轨迹的选点及规划", (r["selection_and_plan_s"] for r in success), False)
columns = [
    "阶段",
    "样本数",
    "工作站均值/ms",
    "工作站P95/ms",
    "Orin情景一/ms",
    "Orin情景二/ms",
    "Thor情景一/ms",
    "Thor情景二/ms",
]
with (H / "车端时延估算.csv").open("w", encoding="utf-8-sig") as fp:
    c = csv.writer(fp)
    c.writerow(columns)
    for row in rows:
        c.writerow([*row[:2], *[round(x, 4) if x is not None else "" for x in row[2:]]])
result = [
    "# 单芯片车载平台时延估算",
    "",
    "本表用本机 RTX 4080 的实测时延评估移植工作量。没有在车载开发板上运行。两种情景是对假设的敏感性计算，实际结果可能超出范围。",
    "",
    "|阶段|次数|工作站均值 / ms|工作站 P95 / ms|DRIVE AGX Orin / ms|DRIVE AGX Thor / ms|",
    "|---|---:|---:|---:|---:|---:|",
]


def fmt(x):
    return "—" if x is None else (f"{x:.3f}" if x < 1 else f"{x:.2f}")


for key, n, t, p, l, h, a, b in rows:
    result.append(
        f"|{key}|{n}|{fmt(t)}|{fmt(p)}|{fmt(l)}～{fmt(h)}|{fmt(a)}～{fmt(b)}|"
    )
result += ["", "## 更新频率", ""]
for key, n, t, p, l, h, a, b in rows[:3]:
    result.append(
        f"- {key}，工作站 {1000/t:.3f} Hz，Orin {1000/h:.2f}～{1000/l:.2f} Hz，Thor {1000/b:.2f}～{1000/a:.2f} Hz。"
    )
result += [
    "",
    "## 计算口径",
    "",
    "1. [NVIDIA DRIVE AGX 开发套件规格](https://developer.nvidia.com/drive/agx)列出单颗 Orin 和 Thor 的峰值内存带宽分别为 200 和 273 GB/s。本机 CUDA 驱动读取到最高显存频率 11,201 MHz，位宽 256 bit，按双倍数据率求得理论带宽 716.864 GB/s。不同精度以及专用加速器计入的峰值 TOPS 不能直接用来换算这套 PyTorch 程序的端到端时延。",
    "2. 设 G 为前端推理、模型生成或同步等待的时间，C 为投影、读写、融合和查表等其余时间。r 为工作站与车端的理论带宽之比。情景一按 0.5G × (1+r) + C 计算，假设 G 中一半随带宽缩放，其余部分耗时不变。情景二按 G × r + 2C 计算，假设 G 全部按带宽缩放，其他步骤耗时翻倍。两项比例为估算假设，未经板端标定。两个平台共用相同的 CPU 倍率，所以查表的估算相同。模型精度、批量、裁剪分辨率与调度方式沿用回放设置，未计入量化、TensorRT、其他车载任务竞争和功耗降频。",
    "3. 六相机两段短序列每组去掉首帧，共22帧。异步新图可用时，部分节点仍在等待复核。单图复核含适用属性是总耗时，不能再与类别复核相加。原69条指令引用已有计时记录，新增28条指令包含首条。两组提示长度及预热条件不同。",
    "4. 选点从可见节点和已解析条件开始计时，不含获取新图、文本解析或按需复核。静止与运动是第三章已写入的节点字段，随条件筛选一起读取，不另计一轮。跟车控制周期不能从查询时间推得。规划计时从语义选点到规划器返回，不含地图加载和事后标注核对。仅有两条生成轨迹，故不报告该项 P95。",
    "5. [原始计时报告]("
    + str(R / "实验报告.md")
    + ")、[异步逐帧记录]("
    + str(folder("async2") / "frames.jsonl")
    + ")、[同步逐帧记录]("
    + str(folder("runtime1") / "frames.jsonl")
    + ")、[选点记录]("
    + str(folder("v53queries2") / "queries.jsonl.gz")
    + ")和[规划记录]("
    + str(folder("v53routes3") / "routes.jsonl.gz")
    + ")可逐项复查。",
]
(H / "车端时延估算.md").write_text("\n".join(result) + "\n")
print("\n".join(result[:20]))
