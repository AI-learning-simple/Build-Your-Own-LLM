#!/usr/bin/env python3
"""第 9 章补充配图（第二批）：16P 显存账本、算子融合 before/after、
FlashAttention 分块、浮点格式的位分配与转换。每张做几何自检并裁白边。"""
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

ASSETS = Path(__file__).resolve().parent
BLUE = "#4C78A8"
GREEN = "#54A24B"
ORANGE = "#F58518"
PURPLE = "#B279A2"
RED = "#E45756"
GRAY = "#8494A3"
DARK = "#2F3438"


class Canvas:
    def __init__(self, w, h):
        self.fig, self.ax = plt.subplots(figsize=(w, h), dpi=170)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")
        self.texts = []
        self.rects = []

    def text(self, x, y, s, size=10, weight="normal", color=DARK, name=None, ha="center", va="center"):
        artist = self.ax.text(x, y, s, fontsize=size, weight=weight, color=color, ha=ha, va=va)
        self.texts.append((name or s[:20], artist))
        return artist

    def box(self, x, y, w, h, fc, ec, name=None, lw=1.5, radius=0.012, z=1):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.002,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        self.ax.add_patch(p)
        self.rects.append((name or f"box{len(self.rects)}", p))
        return p

    def rect(self, x, y, w, h, fc, ec, name=None, lw=1.0, z=2, hatch=None, ls="-"):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
                      zorder=z, hatch=hatch, linestyle=ls)
        self.ax.add_patch(p)
        self.rects.append((name or f"rect{len(self.rects)}", p))
        return p

    def arrow(self, xy, xytext, color=ORANGE, lw=1.6, style="-|>"):
        self.ax.annotate("", xy=xy, xytext=xytext,
                         arrowprops=dict(arrowstyle=style, color=color, lw=lw), zorder=5)

    def save(self, filename):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        tboxes = [(n, a.get_window_extent(renderer=renderer)) for n, a in self.texts]
        rboxes = [(n, p.get_window_extent(renderer=renderer)) for n, p in self.rects]

        def ov(a, b, tol=1.0):
            return (min(a.x1, b.x1) - max(a.x0, b.x0) > tol and
                    min(a.y1, b.y1) - max(a.y0, b.y0) > tol)

        problems = []
        for i in range(len(tboxes)):
            for j in range(i + 1, len(tboxes)):
                if ov(tboxes[i][1], tboxes[j][1]):
                    problems.append(f"[文字之间] {tboxes[i][0]} ↔ {tboxes[j][0]}")
        for tn, tb in tboxes:
            cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
            owners = [rn for rn, rb in rboxes if rb.x0 <= cx <= rb.x1 and rb.y0 <= cy <= rb.y1]
            for rn, rb in rboxes:
                if rn not in owners and ov(tb, rb):
                    problems.append(f"[文字与图形] {tn} ↔ {rn}")
            if owners:
                sb = min((rb for rn, rb in rboxes if rn in owners), key=lambda b: b.width * b.height)
                if (tb.x0 < sb.x0 - 1 or tb.x1 > sb.x1 + 1 or
                        tb.y0 < sb.y0 - 1 or tb.y1 > sb.y1 + 1):
                    problems.append(f"[文字溢出所属框] {tn}")
        if problems:
            print(f"{filename} 自检未通过：")
            for p in problems[:25]:
                print("  -", p)
            raise SystemExit(1)
        out = ASSETS / filename
        self.fig.savefig(out, bbox_inches="tight", facecolor="white")
        from PIL import Image
        import numpy as np
        im = Image.open(out).convert("RGB")
        arr = np.array(im)
        nw = (arr < 245).any(axis=2)
        rows = np.where(nw.any(axis=1))[0]
        cols = np.where(nw.any(axis=0))[0]
        pad = 22
        im.crop((max(0, cols.min() - pad), max(0, rows.min() - pad),
                 min(im.width, cols.max() + pad + 1), min(im.height, rows.max() + pad + 1))).save(out)
        print(f"OK {filename}: {len(tboxes)} 文字 / {len(rboxes)} 图形块，两组检查通过")


# ---------- 图 6：16P 显存账本 ----------
def fig_memory_budget():
    c = Canvas(10.5, 5.2)
    segments = [
        (0.08, 0.125, "参数 BF16\n2P = 140 GB", "#DCEBFA", BLUE),
        (0.205, 0.125, "梯度 BF16\n2P = 140 GB", "#E7F3E5", GREEN),
        (0.330, 0.1757, "FP32 主权重\n4P = 280 GB", "#FFF0D9", ORANGE),
        (0.5097, 0.1757, "Adam 一阶矩\n4P = 280 GB", "#FFE2BC", ORANGE),
        (0.6893, 0.1757, "Adam 二阶矩\n4P = 280 GB", "#FFD3A0", ORANGE),
    ]
    for x, w, label, fc, ec in segments:
        c.rect(x, 0.52, w, 0.16, fc, ec, label[:12], lw=1.8)
        c.text(x + w / 2, 0.60, label, 9.6, "bold", ec)
    c.box(0.08, 0.30, 0.785, 0.13, "#F7F9FB", GRAY, "sum")
    c.text(0.47, 0.365, "模型状态小计 = 2P + 2P + 12P = 16P 字节 → 70B 约 1.12 TB（不含激活与缓冲）",
           10.2, "bold", DARK)
    c.box(0.08, 0.12, 0.785, 0.12, "#FCEDED", RED, "note")
    c.text(0.47, 0.18, "优化器状态 12P 占 75%：ZeRO 先切它；激活随批次和序列长度另算", 9.8, "bold", RED)
    c.save("training_memory_budget.png")


# ---------- 图 7：算子融合 before/after ----------
def fig_kernel_fusion():
    c = Canvas(11.0, 5.2)
    c.text(0.05, 0.80, "融合前", 11, "bold", RED, ha="left")
    for i, (x, label) in enumerate([(0.13, "Kernel 1"), (0.42, "Kernel 2"), (0.71, "Kernel 3")]):
        c.box(x, 0.70, 0.17, 0.13, "#FCEDED", RED, f"k{i}", lw=1.7)
        c.text(x + 0.085, 0.765, label, 10, "bold", RED)
    c.box(0.325, 0.70, 0.055, 0.13, "#F7F9FB", GRAY, "tmp1", radius=0.006)
    c.text(0.3525, 0.765, "H", 9, "bold", GRAY)
    c.box(0.615, 0.70, 0.055, 0.13, "#F7F9FB", GRAY, "tmp2", radius=0.006)
    c.text(0.6425, 0.765, "H", 9, "bold", GRAY)
    c.arrow((0.325, 0.765), (0.30, 0.765), RED, 1.4)
    c.arrow((0.42, 0.765), (0.38, 0.765), RED, 1.4)
    c.arrow((0.615, 0.765), (0.59, 0.765), RED, 1.4)
    c.arrow((0.71, 0.765), (0.67, 0.765), RED, 1.4)
    c.text(0.50, 0.645, "H = 中间张量写进全局显存，下一个内核再读回", 9.2, "normal", RED)

    c.text(0.05, 0.46, "融合后", 11, "bold", GREEN, ha="left")
    c.box(0.18, 0.34, 0.64, 0.16, "#E7F3E5", GREEN, "fused", lw=2.0)
    c.text(0.50, 0.455, "一个融合 Kernel", 11, "bold", GREEN)
    c.text(0.50, 0.40, "中间结果留在寄存器 / 共享内存，不物化到 HBM", 9.4, "normal", DARK)
    c.arrow((0.50, 0.24), (0.50, 0.34), GREEN, 1.5)
    c.box(0.34, 0.14, 0.32, 0.10, "#F7F9FB", GRAY, "out")
    c.text(0.50, 0.19, "输出", 10, "bold", DARK)
    c.text(0.86, 0.42, "省两处：", 10, "bold", DARK)
    c.text(0.86, 0.35, "内核启动", 9.2, "normal", GREEN)
    c.text(0.86, 0.29, "中间读写", 9.2, "normal", GREEN)
    c.save("kernel_fusion.png")


# ---------- 图 8：FlashAttention 分块 ----------
def fig_flashattn():
    c = Canvas(11.5, 5.6)
    c.text(0.24, 0.88, "朴素 Attention", 11, "bold", RED)
    for label, x in [("Q", 0.04), ("K", 0.15), ("V", 0.26)]:
        c.box(x, 0.66, 0.09, 0.11, "#FCEDED", RED, f"qkv_{label}")
        c.text(x + 0.045, 0.715, label, 11, "bold", RED)
    c.box(0.42, 0.60, 0.26, 0.23, "#FCEDED", RED, "big_matrix", lw=2.0)
    c.text(0.55, 0.775, "完整 N×N 分数矩阵", 9.8, "bold", RED)
    for r in range(5):
        for col in range(8):
            c.rect(0.44 + col * 0.0295, 0.625 + r * 0.026, 0.027, 0.023, "#FFFFFF", RED, f"na{r}{col}", lw=0.6)
    c.arrow((0.42, 0.715), (0.35, 0.715), RED, 1.4)
    c.text(0.55, 0.57, "写回 HBM → 读出 Softmax → 再写 → 再读乘 V", 8.8, "normal", RED)
    c.box(0.76, 0.63, 0.20, 0.18, "#F7F9FB", GRAY, "hbm1")
    c.text(0.86, 0.745, "HBM", 10, "bold", GRAY)
    c.text(0.86, 0.68, "大量往返", 9, "normal", RED)

    c.text(0.24, 0.47, "FlashAttention", 11, "bold", GREEN)
    c.box(0.05, 0.22, 0.32, 0.19, "#E7F3E5", GREEN, "tiles", lw=1.8)
    c.text(0.21, 0.375, "K / V 切成小块 tile", 9.6, "bold", GREEN)
    for r in range(3):
        for col in range(4):
            c.rect(0.09 + col * 0.065, 0.25 + r * 0.033, 0.056, 0.027, "#FFFFFF", GREEN, f"tile{r}{col}", lw=0.8)
    c.arrow((0.45, 0.315), (0.37, 0.315), GREEN, 1.5)
    c.box(0.45, 0.22, 0.26, 0.19, "#DCEBFA", BLUE, "sram", lw=1.8)
    c.text(0.58, 0.375, "SRAM 里算一小块", 9.6, "bold", BLUE)
    c.text(0.58, 0.325, "在线 Softmax", 9.2, "normal", BLUE)
    c.text(0.58, 0.275, "滚动更新输出", 9.2, "normal", BLUE)
    c.arrow((0.79, 0.315), (0.71, 0.315), GREEN, 1.5)
    c.box(0.79, 0.22, 0.17, 0.19, "#F0F8EF", GREEN, "result", lw=1.6)
    c.text(0.875, 0.345, "输出", 10, "bold", GREEN)
    c.text(0.875, 0.285, "分块累积", 9, "normal", GREEN)
    c.box(0.10, 0.045, 0.80, 0.10, "#F7F9FB", GRAY, "foot")
    c.text(0.50, 0.095, "省的是 N×N 中间矩阵的完整物化；稠密注意力的 O(N²) 计算量并没有变成线性", 9.6, "bold", DARK)
    c.save("flashattn_tiling.png")


# ---------- 图 9：浮点格式的位分配与转换 ----------
def fig_float_formats():
    c = Canvas(12.6, 6.8)
    x0, bitw = 0.155, 0.0195
    exp_hi = x0 + 9 * bitw          # 指数右边界
    cut = x0 + 16 * bitw            # 第 16 位，16 位格式的右边界
    end32 = x0 + 32 * bitw          # FP32 右边界
    h = 0.098
    sign_fc, sign_ec = "#E8EAEC", GRAY
    exp_fc, exp_ec = "#FFF0D9", ORANGE
    man_fc, man_ec = "#DCEBFA", BLUE

    c.text(0.155, 0.972, "灰＝符号位　橙＝指数位　蓝＝尾数位",
           9.2, "normal", GRAY, name="legend", ha="left")
    c.text(cut, 0.972, "在第 16 位切开", 9.2, "normal", ORANGE, name="cutlabel")
    c.ax.plot([cut, cut], [0.520, 0.948], color=GRAY, lw=1.0,
              linestyle=(0, (4, 3)), zorder=3)

    def row(y, name, name_color, segments):
        for xs, w, fc, ec, lbl, ht in segments:
            c.rect(xs, y, w, h, fc, ec, f"{name}-{lbl or 'sign'}", lw=1.2, hatch=ht)
            if lbl:
                c.text(xs + w / 2, y + h / 2, lbl, 9.4, "normal", DARK)
        c.text(0.145, y + h / 2, name, 11.4, "bold", name_color, ha="right")

    # FP32：低 16 位切掉就是 BF16
    row(0.845, "FP32", BLUE, [
        (x0, bitw, sign_fc, sign_ec, "", None),
        (x0 + 1 * bitw, 8 * bitw, exp_fc, exp_ec, "8 位指数", None),
        (exp_hi, 7 * bitw, man_fc, man_ec, "高 7 位尾数", None),
        (cut, 16 * bitw, "#F4F6F8", GRAY, "低 16 位 · 丢弃", "///"),
    ])
    c.text(0.790, 0.894, "32 位", 9.2, "normal", GRAY, name="fp32bits", ha="left")
    c.arrow((0.400, 0.787), (0.400, 0.843), color=ORANGE)
    c.text(0.415, 0.815, "截断，或按最近偶数舍入", 9.0, "normal", DARK,
           name="cutnote", ha="left")

    # BF16：与 FP32 高 16 位逐位对应
    row(0.685, "BF16", RED, [
        (x0, bitw, sign_fc, sign_ec, "", None),
        (x0 + 1 * bitw, 8 * bitw, exp_fc, exp_ec, "8 位指数", None),
        (exp_hi, 7 * bitw, man_fc, man_ec, "7 位尾数", None),
    ])
    c.text(0.490, 0.734, "＝ FP32 的高 16 位：指数与范围都不变",
           9.4, "normal", DARK, name="bf16note", ha="left")

    # FP16：同样 16 位，分法相反
    row(0.545, "FP16", GREEN, [
        (x0, bitw, sign_fc, sign_ec, "", None),
        (x0 + 1 * bitw, 5 * bitw, exp_fc, exp_ec, "5 位指数", None),
        (x0 + 6 * bitw, 10 * bitw, man_fc, man_ec, "10 位尾数", None),
    ])
    c.text(0.490, 0.594, "同为 16 位：指数更窄 → 范围小；尾数更宽 → 精度高",
           9.4, "normal", DARK, name="fp16note", ha="left")

    c.text(0.155, 0.500,
           "BF16 用指数换范围，FP16 用范围换精度；FP32 的低 16 位对 BF16 没有任何贡献",
           9.8, "bold", DARK, name="caption", ha="left")

    # 转换关系
    c.text(0.155, 0.408, "转换的方向决定损失：往宽转无损，往窄转有损",
           10.2, "bold", DARK, name="convtitle", ha="left")
    boxes = [(0.155, "FP16", "#E7F3E5", GREEN), (0.450, "FP32", "#DCEBFA", BLUE),
             (0.745, "BF16", "#FCEDED", RED)]
    for bx, label, fc, ec in boxes:
        c.box(bx, 0.200, 0.155, 0.100, fc, ec, f"node{label}", lw=1.6)
        c.text(bx + 0.0775, 0.250, label, 12.0, "bold", ec)
    c.arrow((0.310, 0.250), (0.450, 0.250), color=DARK, style="<|-|>")
    c.arrow((0.605, 0.250), (0.745, 0.250), color=DARK, style="<|-|>")
    c.text(0.380, 0.150, "加宽无损；收窄可能溢出", 8.8, "normal", DARK, name="l1")
    c.text(0.675, 0.150, "加宽无损；收窄丢掉低 16 位", 8.8, "normal", DARK, name="l2")
    c.text(0.155, 0.078,
           "BF16 与 FP16 互不包含：谁都不能直接保留对方的全部信息，转换通常经 FP32 中转。",
           9.2, "normal", GRAY, name="foot", ha="left")
    c.save("float_formats.png")


if __name__ == "__main__":
    fig_memory_budget()
    fig_kernel_fusion()
    fig_flashattn()
    fig_float_formats()
