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
    with matplotlib.rc_context({'pdf.fonttype':42}):
        fig.savefig((ROOT/'figures'/filename).with_suffix('.pdf'),facecolor='white',bbox_inches='tight',pad_inches=.055)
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
    """图2.4。路径采样点给出车身矩形中心，切线给出航向。"""
    import numpy as np
    from matplotlib.transforms import Affine2D

    width, height = 14.6, 14.6 * 794 / 1997
    fig = plt.figure(figsize=(width / 2.54, height / 2.54))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height), aspect='equal')
    ax.axis('off')
    edge, lane, surface = '#465b67', '#627582', '#eef2f5'
    bottom, middle, top = 1.00, 2.85, 4.70
    left, right = 0.14, width - 0.14

    def direction(x, y, sign):
        # 同一个箭头以中心为基准镜像，方向不表示车速或权重。
        glyph = np.array([[-.49, -.035], [.16, -.035], [.16, -.135], [.49, 0],
                          [.16, .135], [.16, .035], [-.49, .035]])
        ax.add_patch(Polygon(glyph * [sign, 1] + [x, y], fc=lane, ec='none', zorder=3))

    def route(x):
        return 1.76 + .44 * (1 + np.tanh((x - 6.12) / 1.75)) / 2

    # 道路两端向图外延伸。实线表示道路边界，虚线分隔两个行驶方向。
    ax.add_patch(Rectangle((left, bottom), right-left, top-bottom, fc=surface, ec='none'))
    for y in (bottom, top):
        ax.plot([left, right], [y, y], c=edge, lw=1.18, solid_capstyle='butt')
    ax.plot([left, right], [middle, middle], color=lane, lw=.86, ls=(0, (6, 4)))
    for x in (1.03, width-1.03):
        direction(x, (middle+top)/2, -1)
        direction(x, (bottom+middle)/2, 1)
    direction(width/2, (middle+top)/2, -1)

    start, end, car, obstacle = 2.10, 12.50, 6.12, 9.40
    x = np.linspace(start, end, 361)
    ax.plot(x, route(x), color=BLUE, lw=1.65, zorder=4)
    # 矩形相对于中心旋转，保持长边与采样位置的切线平行。
    angle = np.arctan2(route(car+.001)-route(car-.001), .002)
    pose = Affine2D().rotate(angle).translate(car, route(car)) + ax.transData
    ax.add_patch(Rectangle((-.94, -.39), 1.88, .78, transform=pose, fc='#cde3ee',
                           ec=BLUE, lw=1.08, zorder=3))
    ax.scatter([car], [route(car)], s=16, fc=BLUE, ec='white', lw=.65, zorder=5)
    ax.scatter([start], [route(start)], s=32, fc='white', ec=BLUE, lw=1.4, zorder=5)
    ax.scatter([end], [route(end)], s=33, fc=BLUE, ec='white', lw=.7, zorder=5)
    with matplotlib.rc_context({'hatch.linewidth': .54}):
        ax.add_patch(Rectangle((obstacle-.53, 1.13), 1.06, .53, fc='#f9ebe2',
                               ec=AMBER, lw=.95, hatch='////', zorder=4))

    # 图例只说明通用符号，四处具体位置统一在路外标注。
    key_y = 5.28
    ax.add_patch(Rectangle((1.29, key_y-.15), .92, .30, fc=surface, ec=edge, lw=.72))
    direction(6.12, key_y, 1)
    ax.plot([10.08, 11.06], [key_y, key_y], c=BLUE, lw=1.65, solid_capstyle='butt')
    for x, title in [(2.43, '可行驶区域'), (6.83, '车道方向'), (11.28, '规划路线')]:
        label(ax, x, key_y, title, ha='left', fontsize=10.2)
    for x, y, name in [(start, route(start)-.15, '起点'),
                       (car, route(car)-.39/np.cos(angle), '车身轮廓'),
                       (obstacle, 1.13, '障碍物'), (end, route(end)-.14, '接近点')]:
        ax.plot([x, x], [.60, y], color=edge, lw=.62, zorder=2.5, solid_capstyle='butt')
        label(ax, x, .31, name, fontsize=10.2)
    dest = ROOT / 'figures' / '图2.4_道路约束与车身占用.png'
    fig.savefig(dest, dpi=400, facecolor='white')
    with matplotlib.rc_context({'pdf.fonttype': 42}):
        fig.savefig(dest.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def overview():
    fig, ax = plt.subplots(figsize=(6.3, 2.27))
    ax.set(xlim=(0, 12.65), ylim=(0, 4.45))
    ax.axis("off")

    def box(x, y, caption, content):
        ax.add_patch(FancyBboxPatch((x,y),3.43,1.26,boxstyle="round,pad=0.05,rounding_size=0.12",
                                    facecolor=LIGHT,edgecolor=BLUE,linewidth=1.0))
        label(ax,x+1.715,y+0.84,caption,color=BLUE,fontsize=9.1)
        label(ax,x+1.715,y+0.36,content,fontsize=8.3)
    box(0.3,2.89,"传感器对齐","图像、点云与位姿")
    box(4.63,2.89,"三维对象建图","深度估计和跨帧关联")
    box(8.96,2.89,"空间关系构建","对象方位和距离")
    box(8.96,0.29,"导航目标选择","指令解析及图查询")
    box(4.63,0.29,"导航规划","接近位置和导航路线")
    for start,end in [((3.90,3.52),(4.46,3.52)),((8.22,3.52),(8.79,3.52)),
                      ((10.68,2.76),(10.68,1.70)),((8.79,0.92),(8.22,0.92))]:
        arrow(ax,start,end)
    label(ax,2.0,0.92,"道路地图",color=GRAY,fontsize=8.7)
    arrow(ax,(3.03,0.92),(4.46,0.92),color=GRAY,linestyle="--")
    finish(fig, "图2.5_系统总体流程.png")


if __name__ == "__main__":
    projection()
    road()
    overview()
