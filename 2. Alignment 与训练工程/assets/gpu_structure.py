#!/usr/bin/env python3
"""生成 GPU 内部结构层级图：GPU → SM → Warp / CUDA Core / Tensor Core。

图分三栏：左侧 GPU 芯片里的多个 SM；中间放大一个 SM 的内部；右侧概念对照。
生成后做程序化几何自检：文字之间、文字与图形、标题与内容三组重叠检查。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

FONT_CANDIDATES = ["PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Source Han Sans SC"]
FONT_PATHS = ["/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/STHeiti Light.ttc", "C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
for font_path in FONT_PATHS:
    if Path(font_path).exists():
        fm.fontManager.addfont(font_path)
available = {font.name for font in fm.fontManager.ttflist}
font_name = next((name for name in FONT_CANDIDATES if name in available), None)
if font_name is None:
    installed_path = next((path for path in FONT_PATHS if Path(path).exists()), None)
    font_name = fm.FontProperties(fname=installed_path).get_name() if installed_path else "DejaVu Sans"
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

# 配色：按组件固定，跨图一致
C_GPU = "#DCEBFA"
C_GPU_EDGE = "#4C78A8"
C_SM = "#EAF2FB"
C_SM_FOCUS = "#FCE4D6"
C_SM_EDGE = "#4C78A8"
C_WARP = "#F58518"
C_WARP_BG = "#FFF0D9"
C_CUDA = "#54A24B"
C_CUDA_BG = "#E7F3E5"
C_TENSOR = "#B279A2"
C_TENSOR_BG = "#F3E9F1"
C_MEM_BG = "#ECEFF2"
C_MEM_EDGE = "#8494A3"

fig, ax = plt.subplots(figsize=(14.2, 8.4), dpi=180)
ax.set_xlim(0.014, 0.714)
ax.set_ylim(0, 1)
ax.axis("off")

texts = []          # (name, artist)
rects = []          # (name, patch)


def add_text(name, x, y, s, **kw):
    t = ax.text(x, y, s, **kw)
    texts.append((name, t))
    return t


def add_box(name, xy, w, h, fc, ec, lw=1.6, radius=0.012, z=1):
    p = FancyBboxPatch(xy, w, h,
                       boxstyle=f"round,pad=0.002,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    rects.append((name, p))
    return p


def add_rect(name, xy, w, h, fc, ec, lw=1.0, z=2):
    p = Rectangle(xy, w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    rects.append((name, p))
    return p


add_text("title", 0.360, 0.965, "GPU 内部结构：SM、Warp、CUDA Core、Tensor Core 的关系",
         ha="center", va="center", fontsize=18, weight="bold", color="#222222")
add_text("subtitle", 0.360, 0.915,
         "GPU 由许多 SM 组成；Warp 是线程的组织与调度方式，CUDA Core / Tensor Core 是真正干活的硬件单元",
         ha="center", va="center", fontsize=10.5, color="#555555")

# ---------- 左栏：GPU 芯片，内部多个 SM ----------
add_box("gpu", (0.030, 0.330), 0.270, 0.510, C_GPU, C_GPU_EDGE, lw=2.2, radius=0.020)
add_text("gpu_label", 0.165, 0.795, "GPU 芯片", ha="center", va="center",
         fontsize=13, weight="bold", color=C_GPU_EDGE)
add_text("gpu_sub", 0.165, 0.768, "由大量 SM 组成（车间群）", ha="center", va="center",
         fontsize=9.2, color="#555555")

sm_xs = [0.046, 0.131, 0.216]
sm_ys = [0.640, 0.520, 0.400]
for row, y in enumerate(sm_ys):
    for col, x in enumerate(sm_xs):
        idx = row * 3 + col
        focus = (idx == 4)
        add_rect(f"sm_{idx}", (x, y), 0.069, 0.098,
                 C_SM_FOCUS if focus else C_SM,
                 C_WARP if focus else C_SM_EDGE,
                 lw=2.4 if focus else 1.2)
        add_text(f"sm_{idx}_label", x + 0.0345, y + 0.049, "SM",
                 ha="center", va="center", fontsize=10.5,
                 weight="bold" if focus else "normal",
                 color=C_WARP if focus else C_GPU_EDGE)
add_text("gpu_foot", 0.165, 0.360, "橙框的 SM 放大到中间 →", ha="center", va="center",
         fontsize=9.5, color=C_WARP)

# ---------- 中栏：一个 SM 放大 ----------
add_box("sm_big", (0.345, 0.330), 0.345, 0.510, "#FAFCFE", C_SM_EDGE, lw=2.2, radius=0.020)
add_text("sm_big_label", 0.517, 0.795, "一个 SM（车间）", ha="center", va="center",
         fontsize=13, weight="bold", color=C_GPU_EDGE)
add_text("sm_big_sub", 0.517, 0.758, "有自己的调度器、计算核心、寄存器与片上缓存",
         ha="center", va="center", fontsize=9.3, color="#555555")

# Warp 调度器带
add_box("warp_band", (0.365, 0.648), 0.305, 0.086, C_WARP_BG, C_WARP, lw=1.8, radius=0.010)
add_text("warp_band_label", 0.517, 0.708,
         "Warp 调度器（班组）：32 个线程一组",
         ha="center", va="center", fontsize=9.8, weight="bold", color=C_WARP)
add_text("warp_band_sub", 0.517, 0.674, "同一条指令同步发给组内线程（SIMT）",
         ha="center", va="center", fontsize=8.6, color=C_WARP)

# CUDA Core 与 Tensor Core 两块执行区
add_box("cuda_zone", (0.365, 0.455), 0.145, 0.165, C_CUDA_BG, C_CUDA, lw=1.8, radius=0.010)
add_text("cuda_zone_label", 0.4375, 0.594, "CUDA Core（工人）", ha="center", va="center",
         fontsize=10, weight="bold", color=C_CUDA)
for r in range(3):
    for c in range(4):
        add_rect(f"cuda_cell_{r}_{c}", (0.378 + c * 0.031, 0.482 + r * 0.030),
                 0.024, 0.022, C_CUDA_BG, C_CUDA, lw=0.9)
add_text("cuda_zone_sub", 0.4375, 0.468, "标量乘加 FMA", ha="center", va="center",
         fontsize=9, color=C_CUDA)

add_box("tensor_zone", (0.525, 0.455), 0.145, 0.165, C_TENSOR_BG, C_TENSOR, lw=1.8, radius=0.010)
add_text("tensor_zone_label", 0.5975, 0.594, "Tensor Core（专用线）", ha="center", va="center",
         fontsize=9.6, weight="bold", color=C_TENSOR)
for r in range(2):
    for c in range(2):
        add_rect(f"tensor_cell_{r}_{c}", (0.548 + c * 0.052, 0.500 + r * 0.043),
                 0.044, 0.033, C_TENSOR_BG, C_TENSOR, lw=1.0)
add_text("tensor_zone_sub", 0.5975, 0.468, "小块矩阵乘加 MMA", ha="center", va="center",
         fontsize=9, color=C_TENSOR)

# 从调度器指向两类执行单元的箭头
ax.annotate("", xy=(0.4375, 0.622), xytext=(0.4375, 0.648),
            arrowprops=dict(arrowstyle="-|>", color=C_WARP, lw=1.6), zorder=4)
ax.annotate("", xy=(0.5975, 0.622), xytext=(0.5975, 0.648),
            arrowprops=dict(arrowstyle="-|>", color=C_WARP, lw=1.6), zorder=4)

# 片上存储
add_box("mem_zone", (0.365, 0.365), 0.305, 0.062, C_MEM_BG, C_MEM_EDGE, lw=1.3, radius=0.008)
add_text("mem_label_1", 0.517, 0.408, "寄存器文件：每线程私有",
         ha="center", va="center", fontsize=9.0, color="#4A5763")
add_text("mem_label_2", 0.517, 0.383, "共享内存 / L1：block 内共享",
         ha="center", va="center", fontsize=9.0, color="#4A5763")

# ---------- 底部：层级串联 ----------
add_text("chain", 0.360, 0.225,
         "GPU  →  多个 SM  →  SM 内用 Warp 调度 32 线程  →  线程在 CUDA Core 或 Tensor Core 上执行",
         ha="center", va="center", fontsize=12, weight="bold", color="#333333")
add_text("note", 0.360, 0.170,
         "注意：Warp 与 block 是线程组织方式，不是物理芯片；block 的所有线程都在同一个 SM 上运行。",
         ha="center", va="center", fontsize=10, color="#666666")

# ================= 程序化几何自检 =================
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

text_boxes = []
for name, artist in texts:
    text_boxes.append((name, artist.get_window_extent(renderer=renderer)))

rect_boxes = []
for name, patch in rects:
    rect_boxes.append((name, patch.get_window_extent(renderer=renderer)))


def overlaps(a, b, tol=1.0):
    """两个 bbox 是否有实质重叠（留 1px 容差避免边缘接触误报）。"""
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return ix > tol and iy > tol


problems = []

# 1) 文字之间
for i in range(len(text_boxes)):
    for j in range(i + 1, len(text_boxes)):
        n1, b1 = text_boxes[i]
        n2, b2 = text_boxes[j]
        if overlaps(b1, b2):
            problems.append(f"[文字之间] {n1} ↔ {n2}")

# 2) 文字与图形：文字中心落在哪些框内，这些框视为所属；与其他框重叠则报错
#    同时检查文字是否完整落在最小的所属框内（防止文字溢出框外）
for tname, tb in text_boxes:
    cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
    owners = []
    for rname, rb in rect_boxes:
        if rb.x0 <= cx <= rb.x1 and rb.y0 <= cy <= rb.y1:
            owners.append(rname)
    for rname, rb in rect_boxes:
        if rname in owners:
            continue
        if overlaps(tb, rb):
            problems.append(f"[文字与图形] {tname} ↔ {rname}")
    if owners:
        # 取面积最小的所属框，文字必须完整落在其中
        smallest = min(owners, key=lambda n: next(
            b for nn, b in rect_boxes if nn == n).width * next(
            b for nn, b in rect_boxes if nn == n).height)
        sb = next(b for nn, b in rect_boxes if nn == smallest)
        tol = 1.0
        if (tb.x0 < sb.x0 - tol or tb.x1 > sb.x1 + tol or
                tb.y0 < sb.y0 - tol or tb.y1 > sb.y1 + tol):
            problems.append(f"[文字溢出所属框] {tname} 超出 {smallest}")

# 3) 标题与内容：标题/副标题 bbox 不得与任何非标题文字重叠，且必须位于内容区上方
title_names = {"title", "subtitle"}
title_bottom = min(b.y0 for n, b in text_boxes if n in title_names)
content_top = max(b.y1 for n, b in text_boxes if n not in title_names)
if title_bottom < content_top:
    problems.append(f"[标题与内容] 标题区下沿 {title_bottom:.1f}px 低于内容区上沿 {content_top:.1f}px")
for n1, b1 in text_boxes:
    if n1 not in title_names:
        continue
    for n2, b2 in text_boxes:
        if n2 not in title_names and overlaps(b1, b2):
            problems.append(f"[标题与内容] {n1} ↔ {n2}")

if problems:
    print("几何自检未通过：")
    for p in problems[:40]:
        print("  -", p)
    raise SystemExit(1)

print(f"几何自检通过：{len(text_boxes)} 个文字、{len(rect_boxes)} 个图形块，三组检查均无重叠")

output = Path(__file__).resolve().parent / "gpu_structure.png"
fig.savefig(output, bbox_inches="tight", facecolor="white")

# 裁掉 tight 仍残留的纯白边缘（底部/顶部/左右），避免文档里留下大片空白
from PIL import Image
import numpy as np

img = Image.open(output).convert("RGB")
arr = np.array(img)
nonwhite = (arr < 245).any(axis=2)
rows = np.where(nonwhite.any(axis=1))[0]
cols = np.where(nonwhite.any(axis=0))[0]
pad = 24
top = max(0, int(rows.min()) - pad)
bottom = min(img.height, int(rows.max()) + pad + 1)
left = max(0, int(cols.min()) - pad)
right = min(img.width, int(cols.max()) + pad + 1)
img.crop((left, top, right, bottom)).save(output)
print(f"saved to {output} (cropped to {right-left}x{bottom-top})")
