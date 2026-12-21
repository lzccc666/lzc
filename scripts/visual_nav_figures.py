"""Render observed crops and the planner's world coordinates without manual point placement."""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path

import numpy as np
from matplotlib import font_manager as fm
from matplotlib import patches as patches
from matplotlib import pyplot as plt
from PIL import Image
from shapely import affinity
from shapely.geometry import box

from conceptgraph.navigation.navstage2_20261124 import MethodMap
from conceptgraph.navigation.visual_review import (
    D,
    N,
    R,
    S,
    crop,
    lines,
    read,
)
from scripts import vehicle_center_navigation_20261208 as vc

font = Path.home() / ".local/share/fonts/SimSun.ttf"
fm.fontManager.addfont(str(font))
ink = "#182f44"
green = "#007464"
rust = "#b14914"
blue = "#16529a"
mpl.rcParams.update(
    {
        "font.family": fm.FontProperties(fname=str(font)).get_name(),
        "font.size": 12,
        "axes.unicode_minus": False,
        "text.color": ink,
        "pdf.fonttype": 42,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#728392",
    }
)


def export(fig, name):
    for ext, dpi in [("png", 360), ("pdf", 300)]:
        fig.savefig(R / (name + "." + ext), dpi=dpi, bbox_inches="tight", pad_inches=0.065)
    plt.close(fig)
    im = Image.open(R / (name + ".png"))
    im.thumbnail((1000, 900))
    im.convert("RGB").save(R / (name + "_preview.jpg"), quality=93)


def show(f, rect, pic):
    ax = f.add_axes(rect)
    ax.imshow(pic)
    ax.axis("off")
    return ax


def camera(f, rect, views):
    ax = show(f, rect, Image.open(views[0][0]["path"]))
    for o, n, col in views:
        assert o["path"] == views[0][0]["path"]
        x, y, r, b = o["box"]
        for c, w in [("white", 2.9), (col, 1.8)]:
            ax.add_patch(patches.Rectangle((x, y), r - x, b - y, ec=c, fill=False, lw=w))
        ax.text(
            (x + r) / 2,
            y - 26,
            str(n),
            color="white",
            fontsize=11,
            va="bottom",
            ha="center",
            bbox=dict(facecolor=col, edgecolor="white", pad=2, lw=0.6),
        )


def main():
    u = read(N / (S + "replay3") / "updates.json")
    cat = read(D / "catalog.json")

    def obs(fid, no):
        return cat[u[fid]["track-%08d" % no]["evidence"]]

    a = obs("scene-0016:36", 338)
    b = obs("scene-0324:2", 27)
    c = obs("scene-0324:2", 28)
    f = plt.figure(figsize=(10, 7.55))
    camera(f, [0, 0.555, 0.526, 0.395], [(a, 338, green)])
    show(f, [0.57, 0.625, 0.195, 0.245], crop(a))
    for j, line in enumerate(["节点 338", "多帧投票　货车", "图像复核　小汽车", "静止确认　通过"]):
        f.text(0.79, 0.841 - 0.063 * j, line, color=green if j == 2 else ink)
    f.text(0.5, 0.502, "（a）类别复核前无候选，复核后选中节点 338", ha="center", fontsize=13)
    camera(f, [0, 0.067, 0.526, 0.395], [(b, 27, green), (c, 28, rust)])
    for j, (im, title, sub, col) in enumerate(
        [(c, "节点 28　白色", "15.78 m　排除", rust), (b, "节点 27　灰色", "16.46 m　选中", green)]
    ):
        y = 0.365 - j * 0.202
        show(f, [0.568, y - 0.098, 0.193, 0.19], crop(im))
        f.text(0.787, y + 0.017, title, color=col)
        f.text(0.787, y - 0.044, sub)
    f.text(0.5, 0.012, "（b）指定灰色小汽车后，目标由节点 28 改为节点 27", ha="center", fontsize=13)
    export(f, "图1_类别复核与颜色筛选")
    route = next(
        x for x in lines(N / (S + "plan4") / "routes.jsonl.gz") if x["extra_id"] == 21 and x["arm"] == 2
    )
    task = next(x for x in lines(vc.PLANNER / "method_inputs.jsonl") if x["task_id"] == route["task_id"])
    mp = MethodMap(task["map_location"])
    yaw = task["rear_axle_yaw_rad"]
    xy = np.array([[p["state"]["x"], p["state"]["y"]] for p in route["predicted_rows"]])
    origin = xy[0]
    s = np.sin(yaw)
    co = np.cos(yaw)
    rot = np.array([[s, -co], [co, s]])

    def world(o):
        return affinity.affine_transform(o, [s, -co, co, s, *(-rot @ origin)])

    line = (xy - origin) @ rot.T
    v = route["selected"]
    ctr = np.array(v["center"][:2])
    d = np.array(v["extent"][:2]) / 2
    target = world(box(*(ctr - d), *(ctr + d)))
    print(len(xy), line[-1], target.bounds)
    f = plt.figure(figsize=(10, 5.95))
    pic = obs(route["frame"], 1)
    camera(f, [0, 0.398, 0.57, 0.545], [(pic, 1, green)])
    show(f, [0.002, 0.042, 0.22, 0.30], crop(pic))
    for j, title in enumerate(
        [
            "目标节点 1　黑色小汽车",
            "观测次数　6 次",
            "规划路径长度　%.2f m" % route["path_length_m"],
            "车身与控制约束检查通过",
        ]
    ):
        f.text(0.25, 0.298 - 0.074 * j, title, color=green if j == 0 else ink)
    ax = f.add_axes([0.65, 0.119, 0.34, 0.816])
    boundary = box(-7, -2, 7, 18)
    ax.set_facecolor("#fafaf7")
    road = world(mp.road).intersection(boundary)
    for x in getattr(road, "geoms", [road]):
        if x.geom_type != "Polygon":
            continue
        ax.fill(*x.exterior.xy, fc="#e4ebee", ec="#899ba5", lw=1)
        for ring in x.interiors:
            ax.fill(*ring.xy, fc="#fafaf7", ec="#899ba5", lw=1)
    for lane in mp.lanes.values():
        l = (np.array(lane["centerline"])[:, :2] - origin) @ rot.T
        if np.any((abs(l[:, 0]) <= 7) & (l[:, 1] >= -2) & (l[:, 1] <= 18)):
            ax.plot(*l.T, color="#829598", ls="--", lw=1)
    ax.scatter(*target.centroid.coords[0], s=370, color=green, edgecolor="white", zorder=4)
    ax.text(*target.centroid.coords[0], "1", ha="center", va="center", color="white", zorder=5)
    ax.plot(*line.T, lw=2.8, color=blue)
    for p, lab, col, mark in [(line[0], "起点", blue, "o"), (line[-1], "停车点", rust, "s")]:
        ax.plot(*p, marker=mark, mec="white", ms=8, color=col)
        ax.annotate(
            lab,
            p,
            xytext=(-9, 0),
            textcoords="offset points",
            va="center",
            ha="right",
            color=col,
            bbox=dict(fc="white", ec="none", alpha=0.89, pad=1.2),
        )
    ax.set(
        xlim=(-7, 7),
        ylim=(-2, 18),
        aspect="equal",
        xlabel="横向距离 / m",
        ylabel="纵向距离 / m",
        xticks=[-6, -3, 0, 3, 6],
        yticks=range(0, 19, 3),
    )
    ax.tick_params(labelsize=10)
    export(f, "图2_黑车选点与停车轨迹")
    f, axes = plt.subplots(1, 2, figsize=(10, 3.65), gridspec_kw={"wspace": 0.26})
    for j, (s, ax) in enumerate(zip(["scene-0386", "scene-0252"], axes)):
        for run_id, aug, label, style, col in [
            ("async2", False, "原始建图", "o--", "#4e6580"),
            ("runtime1", True, "同步复核", "^-", rust),
            ("async2", True, "异步复核", "s-", green),
        ]:
            rows = [
                v
                for v in lines(N / (S + run_id) / "frames.jsonl")
                if v["scene"] == s and v["aug"] == aug and v["i"] > 0
            ]
            ax.plot(
                [x["i"] for x in rows],
                [x["total"] for x in rows],
                style,
                ms=5,
                lw=1.45,
                mfc="white",
                mew=1.4,
                c=col,
                label=label,
            )
        ax.set(
            xticks=range(1, 12, 2),
            xlim=(0.65, 11.35),
            ylim=(0, 2.5 if not j else 10),
            xlabel="帧序号",
            ylabel="更新耗时 / s",
        )
        ax.set_title(("（a）" if j == 0 else "（b）") + s, fontsize=12, pad=9)
        ax.grid(axis="y", lw=0.6, c="#d8dfe4")
        ax.spines[["right", "top"]].set_visible(False)
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False
    )
    export(f, "图3_六相机逐帧更新耗时")


if __name__ == "__main__":
    main()
