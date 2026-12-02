#!/usr/bin/env python3
"""生成 GPU 内部结构层级图：GPU → SM → Warp / CUDA Core / Tensor Core。

图分三栏：左侧 GPU 芯片里的多个 SM；中间放大一个 SM 的内部；右侧概念对照。
生成后做程序化几何自检：文字之间、文字与图形两组重叠检查。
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
C_LDST = "#5F7D95"
C_LDST_BG = "#EEF3F7"
C_MEM_BG = "#ECEFF2"
C_MEM_EDGE = "#8494A3"

fig, ax = plt.subplots(figsize=(14.4, 10.2), dpi=180)
ax.set_xlim(0, 1)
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


# ---------- 左栏：GPU 芯片，内部多个 SM ----------
add_box("gpu", (0.015, 0.340), 0.240, 0.560, C_GPU, C_GPU_EDGE, lw=2.2, radius=0.020)
add_text("gpu_label", 0.135, 0.880, "GPU 芯片", ha="center", va="center",
         fontsize=13, weight="bold", color=C_GPU_EDGE)
add_text("gpu_sub", 0.135, 0.853, "由大量 SM 组成", ha="center", va="center",
         fontsize=9.2, color="#555555")

sm_xs = [0.030, 0.105, 0.180]
sm_ys = [0.700, 0.560, 0.420]
for row, y in enumerate(sm_ys):
    for col, x in enumerate(sm_xs):
        idx = row * 3 + col
        focus = (idx == 4)
        add_rect(f"sm_{idx}", (x, y), 0.066, 0.110,
                 C_SM_FOCUS if focus else C_SM,
                 C_WARP if focus else C_SM_EDGE,
                 lw=2.4 if focus else 1.2)
        add_text(f"sm_{idx}_label", x + 0.033, y + 0.055, "SM",
                 ha="center", va="center", fontsize=10.5,
                 weight="bold" if focus else "normal",
                 color=C_WARP if focus else C_GPU_EDGE)
add_text("gpu_foot", 0.135, 0.375, "橙框的 SM 放大到右边 →", ha="center", va="center",
         fontsize=9.5, color=C_WARP)

# ---------- 右栏：一个 SM 放大，内含 4 个子分区 ----------
add_box("sm_big", (0.285, 0.340), 0.700, 0.560, "#FAFCFE", C_SM_EDGE, lw=2.2, radius=0.020)
add_text("sm_big_label", 0.635, 0.880, "一个 SM（车间）= 4 个子分区 + 共享的片上存储",
         ha="center", va="center", fontsize=13, weight="bold", color=C_GPU_EDGE)
add_text("sm_big_sub", 0.635, 0.853,
         "同时驻留多个 warp（A100/H100 每 SM 最多 64 个 warp = 2048 个线程），通常按编号轮流分给 4 个子分区",
         ha="center", va="center", fontsize=9.3, color="#555555")

PART_W, PART_H = 0.325, 0.200
part_xy = [(0.305, 0.625), (0.640, 0.625), (0.305, 0.405), (0.640, 0.405)]
for k, (x0, y0) in enumerate(part_xy):
    add_box(f"part_{k}", (x0, y0), PART_W, PART_H, "#FFFFFF", C_SM_EDGE, lw=1.4, radius=0.008)
    add_text(f"part_{k}_label", x0 + 0.012, y0 + 0.180, f"子分区 {k}",
             ha="left", va="center", fontsize=9.5, weight="bold", color=C_GPU_EDGE)
    # Warp 调度器
    add_rect(f"sched_{k}", (x0 + 0.010, y0 + 0.118), 0.305, 0.040, C_WARP_BG, C_WARP, lw=1.4)
    add_text(f"sched_{k}_label", x0 + 0.1625, y0 + 0.138,
             "Warp 调度器：每周期挑 1 个就绪 warp，发射 1 条指令",
             ha="center", va="center", fontsize=8.4, weight="bold", color=C_WARP)
    # 驻留 warp 池：子分区 k 拿到 warp k, k+4, k+8, ...
    for i in range(4):
        add_rect(f"chip_{k}_{i}", (x0 + 0.010 + i * 0.046, y0 + 0.066), 0.040, 0.034,
                 C_WARP, "#C96A0A", lw=1.0)
        add_text(f"chip_{k}_{i}_label", x0 + 0.010 + i * 0.046 + 0.020, y0 + 0.083,
                 f"W{k + 4 * i}", ha="center", va="center", fontsize=8.2,
                 weight="bold", color="white")
    add_text(f"pool_{k}_label", x0 + 0.200, y0 + 0.083, "… 共至多 16 个 warp",
             ha="left", va="center", fontsize=8.2, color=C_WARP)
    # 执行单元：计算单元与访存单元并列
    add_rect(f"cuda_{k}", (x0 + 0.010, y0 + 0.010), 0.132, 0.044, C_CUDA_BG, C_CUDA, lw=1.4)
    add_text(f"cuda_{k}_label", x0 + 0.076, y0 + 0.032, "CUDA Core（FMA）",
             ha="center", va="center", fontsize=8.0, weight="bold", color=C_CUDA)
    add_rect(f"ldst_{k}", (x0 + 0.148, y0 + 0.010), 0.070, 0.044,
             C_LDST_BG, C_LDST, lw=1.4)
    add_text(f"ldst_{k}_label", x0 + 0.183, y0 + 0.032, "LD/ST",
             ha="center", va="center", fontsize=8.0, weight="bold", color=C_LDST)
    add_rect(f"tensor_{k}", (x0 + 0.224, y0 + 0.010), 0.091, 0.044,
             C_TENSOR_BG, C_TENSOR, lw=1.4)
    add_text(f"tensor_{k}_label", x0 + 0.2695, y0 + 0.032, "Tensor Core",
             ha="center", va="center", fontsize=8.0, weight="bold", color=C_TENSOR)

# 片上存储
add_rect("mem_zone", (0.305, 0.355), 0.660, 0.040, C_MEM_BG, C_MEM_EDGE, lw=1.3)
add_text("mem_label", 0.635, 0.375,
         "每个子分区有自己的寄存器堆（线程私有）；4 个子分区共享 共享内存 / L1（block 内共享）",
         ha="center", va="center", fontsize=9.0, color="#4A5763")

# ---------- 底部：放大看线程 ----------
add_box("thread_panel", (0.015, 0.110), 0.970, 0.200, "#FFFDF8", C_WARP, lw=1.6, radius=0.012)
add_text("thread_panel_title", 0.500, 0.288,
         "放大看线程：一个 block（例：128 个线程）按 32 个一组切成 4 个 warp，分到 4 个子分区",
         ha="center", va="center", fontsize=11, weight="bold", color=C_WARP)
for i in range(4):
    bx = 0.030 + i * 0.240
    add_box(f"warp_box_{i}", (bx, 0.135), 0.225, 0.120, C_WARP_BG, C_WARP, lw=1.4, radius=0.008)
    add_text(f"warp_box_{i}_label", bx + 0.1125, 0.240,
             f"Warp {i}：线程 {32 * i}~{32 * i + 31}",
             ha="center", va="center", fontsize=9.2, weight="bold", color=C_WARP)
    for r in range(2):
        for c in range(16):
            add_rect(f"thr_{i}_{r}_{c}", (bx + 0.0125 + c * 0.0125, 0.190 - r * 0.025),
                     0.0115, 0.021, C_WARP, "#C96A0A", lw=0.6)
    add_text(f"warp_box_{i}_foot", bx + 0.1125, 0.148,
             f"→ 分到子分区 {i}，32 线程共用一条指令流",
             ha="center", va="center", fontsize=8.2, color="#7A4A10")

# ---------- 底部：层级串联 ----------
add_text("chain", 0.500, 0.068,
         "GPU  →  多个 SM  →  SM 内 4 个子分区  →  调度器每周期选 1 个 warp  →  其 32 个线程在 CUDA Core / Tensor Core 上执行",
         ha="center", va="center", fontsize=11.5, weight="bold", color="#333333")
add_text("note", 0.500, 0.030,
         "warp 与 block 都是线程的组织方式，不是硬件单元；一个 block 的所有线程都在同一个 SM 上运行。",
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

if problems:
    print("几何自检未通过：")
    for p in problems[:40]:
        print("  -", p)
    raise SystemExit(1)

print(f"几何自检通过：{len(text_boxes)} 个文字、{len(rect_boxes)} 个图形块，两组检查均无重叠（文字之间、文字与图形）")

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
