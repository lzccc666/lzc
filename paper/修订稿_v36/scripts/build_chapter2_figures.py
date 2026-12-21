"""Draw the Chapter 2 principle diagrams and system overview."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FONT = FontProperties(fname=str(Path.home() / ".local/share/fonts/SimSun.ttf"))
INK = "#182d3a"
BLUE = "#285f82"
AMBER = "#a94d24"
GRAY = "#677682"
LIGHT = "#ebf1f5"


def label(ax, x, y, content, **kwargs):
    defaults = dict(fontproperties=FONT, fontsize=11, color=INK, ha="center", va="center")
    ax.text(x, y, content, **(defaults | kwargs))


def arrow(ax, start, end, color=BLUE, linestyle="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                linewidth=1.1, color=color, linestyle=linestyle))


def finish(fig, filename):
    fig.savefig(ROOT / "figures" / filename, dpi=400, facecolor="white", bbox_inches="tight",
                pad_inches=0.055)
    plt.close(fig)


def projection():
    fig, (ray, pixels) = plt.subplots(1, 2, figsize=(6.3, 2.38))
    fig.subplots_adjust(wspace=0.24, left=0.025, right=0.99, top=0.99, bottom=0.11)
    for ax in (ray, pixels):
        ax.set_aspect("equal")
        ax.axis("off")
    ray.set(xlim=(-0.05, 5.05), ylim=(0.05, 3.35))
    ray.plot([0.35, 4.77], [0.8, 0.8], "--", lw=1, c=GRAY)
    ray.plot([1.72, 1.72], [0.45, 2.50], lw=2.0, c=GRAY)
    ray.plot([0.35, 4.58], [0.8, 2.46], c=BLUE, lw=1.25)
    ray.scatter([0.35, 1.72, 3.25, 4.58], [0.8, 1.338, 1.938, 2.46],
                c=[INK, AMBER, BLUE, BLUE], s=[20, 26, 26, 26], zorder=3)
    label(ray, 0.58, 0.43, "光心")
    label(ray, 1.72, 2.74, "图像平面")
    label(ray, 3.27, 1.63, "近处点")
    label(ray, 4.39, 2.76, "远处点")
    label(ray, 1.09, 1.53, "像素", color=AMBER)
    label(ray, 4.37, 0.59, "光轴", color=GRAY)
    label(ray, 2.45, 0.14, "(a) 透视投影")

    pixels.set(xlim=(0, 5.15), ylim=(0.05, 3.35))
    pixels.add_patch(Rectangle((0.32, 0.53), 4.5, 2.48, fc="white", ec="#a7b1b9", lw=0.8))
    pixels.add_patch(Rectangle((0.86, 0.97), 3.45, 1.64, fc="none", ec=GRAY, ls="--", lw=1.0))
    polygon = [(1.07,1.23),(1.12,1.69),(1.56,1.79),(2.15,2.30),(3.23,2.30),
               (3.63,1.88),(4.03,1.75),(4.05,1.22)]
    pixels.add_patch(Polygon(polygon, fc="#dceef6", ec=BLUE, lw=1.0))
    pixels.scatter([1.37,1.73,2.1,2.42,2.87,3.43,3.7],[1.51,1.65,1.44,1.86,1.72,1.55,1.42],
                   s=13, color=BLUE)
    pixels.scatter([1.00,1.57,3.65,4.12],[2.41,2.09,2.29,2.12], s=16, fc="white", ec=GRAY,
                   linewidth=0.8)
    label(pixels, 2.53, 2.80, "检测框", color=GRAY)
    label(pixels, 2.56, 2.12, "实例掩膜", color=BLUE)
    label(pixels, 2.57, 0.14, "(b) 掩膜采样")
    finish(fig, "图2.1_点云投影与实例掩膜采样.png")


def road():
    fig, ax = plt.subplots(figsize=(6.3, 2.45))
    ax.set_xlim(0.0, 12.1)
    ax.set_ylim(0, 4.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0.5,0.78),11,3.30,fc=LIGHT,ec=GRAY,lw=0.9))
    ax.plot([0.5,11.5],[2.43,2.43],ls=(0,(5,4)),lw=0.9,c=GRAY)
    for position in (1.10,3.63,6.01,8.39,10.52):
        arrow(ax, (position+0.43,3.25), (position,3.25), GRAY)
    arrow(ax, (1.26,1.15), (2.10,1.15))
    arrow(ax, (9.47,1.15), (10.31,1.15))
    ax.plot([1.22,3.2,5,7.5,10.33],[1.6,1.6,1.6,1.88,1.88],lw=2,c=BLUE)
    ax.scatter([1.22,10.33],[1.6,1.88],s=27,c=[BLUE,BLUE],zorder=5,edgecolor="white",lw=0.7)
    ax.add_patch(Rectangle((5.86,1.37), 0.98, 0.52, angle=6.4, ec=BLUE, fc="#cde1ed", alpha=0.92,
                           lw=1.2, rotation_point="center", zorder=4))
    label(ax, 6.28, 2.18, "路线上的车身", color=BLUE)
    ax.add_patch(Rectangle((8.51,1.02),0.56,0.44,fc="#f3dbcf",ec=AMBER,lw=1.1))
    label(ax, 8.79, 0.37, "障碍物", color=AMBER)
    label(ax, 1.2, 0.37, "起点")
    label(ax, 10.35, 0.37, "接近位置")
    label(ax, 5.95, 4.4, "可行驶区域", color=GRAY)
    label(ax, 6.15, 3.62, "车道方向", color=GRAY)
    finish(fig, "图2.2_道路约束与车身占用.png")


def overview():
    fig, ax = plt.subplots(figsize=(6.3, 2.27))
    ax.set(xlim=(0, 12.65), ylim=(0, 4.45))
    ax.axis("off")

    def box(x, y, caption, content):
        ax.add_patch(FancyBboxPatch((x,y),3.43,1.26,boxstyle="round,pad=0.05,rounding_size=0.12",
                                    facecolor=LIGHT,edgecolor=BLUE,linewidth=1.0))
        label(ax,x+1.715,y+0.84,caption,color=BLUE)
        label(ax,x+1.715,y+0.36,content,fontsize=10)
    box(0.3,2.89,"传感器对齐","图像、点云与位姿")
    box(4.63,2.89,"三维对象建图","深度估计和跨帧关联")
    box(8.96,2.89,"空间关系构建","对象方位和距离")
    box(8.96,0.29,"导航目标选择","指令解析及图查询")
    box(4.63,0.29,"导航规划","接近位置和导航路线")
    for start,end in [((3.90,3.52),(4.46,3.52)),((8.22,3.52),(8.79,3.52)),
                      ((10.68,2.76),(10.68,1.70)),((8.79,0.92),(8.22,0.92))]:
        arrow(ax,start,end)
    label(ax,2.0,0.92,"道路地图",color=GRAY)
    arrow(ax,(3.03,0.92),(4.46,0.92),color=GRAY,linestyle="--")
    finish(fig, "图2.3_系统总体流程.png")


if __name__ == "__main__":
    projection()
    road()
    overview()
