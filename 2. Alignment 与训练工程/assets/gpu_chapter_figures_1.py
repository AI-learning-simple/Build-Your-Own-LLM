#!/usr/bin/env python3
"""第 9 章补充配图（第一批）：矩阵乘法并行、HBM/GDDR 结构、延迟隐藏时序、
完整显存层级、三类瓶颈判定。每张图生成后做程序化几何自检并裁掉白边。"""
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

    def text(self, x, y, s, size=10, weight="normal", color=DARK, name=None, ha="center", va="center", rotation=0):
        artist = self.ax.text(x, y, s, fontsize=size, weight=weight, color=color,
                              ha=ha, va=center_fix(va), rotation=rotation)
        self.texts.append((name or s[:20], artist))
        return artist

    def box(self, x, y, w, h, fc, ec, name=None, lw=1.5, radius=0.012, z=1):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.002,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        self.ax.add_patch(p)
        self.rects.append((name or f"box{len(self.rects)}", p))
        return p

    def rect(self, x, y, w, h, fc, ec, name=None, lw=1.0, z=2):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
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
                sb = min((rb for rn, rb in rboxes if rn in owners),
                         key=lambda b: b.width * b.height)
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


def center_fix(v):
    return v


# ---------- 图 1：矩阵乘法并行 ----------
def fig_matmul():
    c = Canvas(11.0, 5.2)
    c.box(0.04, 0.40, 0.17, 0.34, "#E7F3E5", GREEN, "A_box")
    c.text(0.125, 0.685, "A  [1000×1000]", 10.5, "bold", GREEN)
    for r in range(4):
        for col in range(4):
            c.rect(0.055 + col * 0.037, 0.455 + r * 0.052, 0.030, 0.041, "#FFFFFF", GREEN, f"Acell{r}{col}")
    c.text(0.235, 0.57, "×", 22, "bold", DARK)
    c.box(0.27, 0.40, 0.17, 0.34, "#DCEBFA", BLUE, "B_box")
    c.text(0.355, 0.685, "B  [1000×1000]", 10.5, "bold", BLUE)
    for r in range(4):
        for col in range(4):
            c.rect(0.285 + col * 0.037, 0.455 + r * 0.052, 0.030, 0.041, "#FFFFFF", BLUE, f"Bcell{r}{col}")
    c.text(0.465, 0.57, "=", 22, "bold", DARK)
    c.box(0.50, 0.40, 0.29, 0.34, "#FFF0D9", ORANGE, "C_box")
    c.text(0.645, 0.685, "C  [1000×1000]  一百万个输出", 10.5, "bold", ORANGE)
    for r in range(6):
        for col in range(12):
            focus = (r == 2 and col == 5)
            c.rect(0.515 + col * 0.0223, 0.425 + r * 0.041,
                   0.019, 0.034, "#F58518" if focus else "#FFFFFF",
                   ORANGE if focus else "#E0B98A", f"Ccell{r}{col}", lw=1.8 if focus else 0.6)
    c.text(0.645, 0.365, "每个格子独立，可同时算", 9.5, "normal", ORANGE)
    c.text(0.90, 0.60, "高亮格 =", 10.5, "bold", DARK)
    c.text(0.90, 0.52, "点积", 10, "normal", DARK)
    c.text(0.90, 0.455, "1000 次乘加", 10, "normal", DARK)
    c.text(0.90, 0.38, "逐项相乘再相加", 9.5, "normal", ORANGE)
    c.arrow((0.83, 0.57), (0.795, 0.525), ORANGE, 1.4)
    c.box(0.08, 0.16, 0.84, 0.13, "#F7F9FB", GRAY, "foot")
    c.text(0.50, 0.225, "两种并行：不同输出元素之间并行 ✓   单个点积内部也能分块并行 ✓", 10.5, "bold", DARK)
    c.save("matmul_parallel.png")


# ---------- 图 2：HBM vs GDDR 结构 ----------
def fig_hbm_gddr():
    c = Canvas(11.0, 5.6)
    c.box(0.035, 0.30, 0.45, 0.50, "#F0F6FC", BLUE, "hbm_side")
    c.text(0.26, 0.755, "HBM：高带宽内存", 12, "bold", BLUE)
    c.rect(0.10, 0.36, 0.32, 0.075, "#D9E2EC", GRAY, "interposer")
    c.text(0.26, 0.397, "硅中介层（interposer）", 8.6, "normal", DARK)
    for i in range(4):
        y = 0.45 + i * 0.058
        c.rect(0.145, y, 0.155, 0.048, "#DCEBFA", BLUE, f"dram{i}")
        c.text(0.2225, y + 0.024, f"DRAM {i+1}", 8.0, "normal", BLUE)
    c.rect(0.325, 0.45, 0.075, 0.232, "#B8CBE0", BLUE, "gpu_die")
    c.text(0.3625, 0.566, "GPU\n裸片", 8.4, "bold", DARK)
    for x in [0.17, 0.22, 0.27]:
        c.ax.plot([x, x], [0.435, 0.682], color=GRAY, lw=0.7, ls=":", zorder=3)
    c.text(0.26, 0.705, "堆叠 DRAM 与 GPU 并排在中介层上", 8.4, "normal", DARK)
    c.text(0.26, 0.325, "多层堆叠 + TSV 硅通孔 → 接口很宽 → 带宽高、成本高", 9.2, "bold", BLUE)

    c.box(0.515, 0.30, 0.45, 0.50, "#F0F8EF", GREEN, "gddr_side")
    c.text(0.74, 0.755, "GDDR：图形双倍数据率内存", 12, "bold", GREEN)
    c.rect(0.56, 0.40, 0.36, 0.055, "#E3E8EC", GRAY, "pcb")
    c.text(0.74, 0.427, "印刷电路板 PCB", 8.4, "normal", DARK)
    c.rect(0.60, 0.47, 0.28, 0.075, "#C9DCC7", GREEN, "gpu_chip")
    c.text(0.74, 0.507, "GPU 芯片", 9, "bold", DARK)
    for i in range(4):
        x = 0.575 + i * 0.085
        c.rect(x, 0.615, 0.070, 0.060, "#E7F3E5", GREEN, f"gddr{i}")
        c.text(x + 0.035, 0.645, "GDDR", 7.6, "normal", GREEN)
        c.ax.plot([x + 0.035, x + 0.035], [0.545, 0.615], color=GRAY, lw=0.8, zorder=3)
    c.text(0.74, 0.325, "平面颗粒焊在 PCB → 接口窄、频率高 → 便宜、带宽较低", 9.2, "bold", GREEN)
    c.box(0.08, 0.13, 0.84, 0.12, "#F7F9FB", GRAY, "foot")
    c.text(0.50, 0.19, "数据中心卡常用 HBM（A100 HBM2e、H100 HBM3）；消费卡常用 GDDR（4090 GDDR6X、5060 Ti GDDR7）",
           9.6, "normal", DARK)
    c.save("hbm_vs_gddr.png")


# ---------- 图 3：warp 延迟隐藏时序 ----------
def fig_warp_latency():
    c = Canvas(11.0, 5.4)
    x0, x1 = 0.12, 0.90
    c.text(0.05, 0.84, "Warp A", 10, "bold", ORANGE, ha="left")
    c.rect(x0, 0.79, 0.10, 0.10, "#FFF0D9", ORANGE, "A_load")
    c.text(x0 + 0.05, 0.84, "发访存", 8.8, "normal", ORANGE)
    c.rect(x0 + 0.10, 0.79, 0.34, 0.10, "#E8EAEC", GRAY, "A_wait")
    c.text(x0 + 0.27, 0.84, "等 HBM 数据（几百周期）", 8.6, "normal", DARK)
    c.rect(x0 + 0.44, 0.79, 0.34, 0.10, "#FFF0D9", ORANGE, "A_compute")
    c.text(x0 + 0.61, 0.84, "数据回来，继续算", 8.8, "normal", ORANGE)

    c.text(0.05, 0.64, "Warp B", 10, "bold", GREEN, ha="left")
    c.rect(x0, 0.59, 0.44, 0.10, "#E7F3E5", GREEN, "B_compute")
    c.text(x0 + 0.22, 0.64, "一直在算（填补 A 的等待）", 8.8, "normal", GREEN)
    c.rect(x0 + 0.44, 0.59, 0.20, 0.10, "#E8EAEC", GRAY, "B_wait")
    c.text(x0 + 0.54, 0.64, "B 等数据", 8.6, "normal", DARK)
    c.rect(x0 + 0.64, 0.59, 0.14, 0.10, "#E7F3E5", GREEN, "B_compute2")
    c.text(x0 + 0.71, 0.64, "再算", 8.6, "normal", GREEN)

    c.text(0.05, 0.44, "Warp C", 10, "bold", BLUE, ha="left")
    c.rect(x0 + 0.44, 0.39, 0.20, 0.10, "#DCEBFA", BLUE, "C_compute")
    c.text(x0 + 0.54, 0.44, "补上 B 的等待", 8.6, "normal", BLUE)

    c.box(0.30, 0.305, 0.40, 0.055, "#F7F9FB", GRAY, "schedule", radius=0.008)
    c.text(0.50, 0.3325, "调度器：A 等数据 → B 顶上；B 等数据 → C 顶上", 9.0, "bold", DARK)

    c.text(0.02, 0.238, "SM", 9.5, "bold", DARK, ha="left")
    for i in range(10):
        c.rect(x0 + i * 0.078, 0.21, 0.072, 0.065, "#E7F3E5" if i % 2 == 0 else "#DCEBFA",
               GREEN if i % 2 == 0 else BLUE, f"sm_slot{i}")
    c.box(0.20, 0.095, 0.70, 0.09, "#F7F9FB", GRAY, "busy_note")
    c.text(0.55, 0.14, "始终有活干 → 等待被藏在别的 warp 的计算里", 9.0, "bold", DARK)
    c.box(0.06, 0.015, 0.88, 0.045, "#FCEDED", RED, "warn")
    c.text(0.50, 0.0375, "若驻留 warp 太少（占用率低）→ 大家都等 → SM 空转，延迟藏不住", 8.8, "bold", RED)
    c.save("warp_latency_hiding.png")


# ---------- 图 4：完整显存层级 ----------
def fig_memory_hierarchy():
    c = Canvas(10.0, 5.8)
    levels = [
        (0.76, 0.24, "寄存器 Register", "每线程私有 · 最快 · 数量最少", "#E7F3E5", GREEN),
        (0.66, 0.34, "共享内存 / L1", "每 block / SM 可见 · 几十~几百 KB", "#DCEBFA", BLUE),
        (0.56, 0.44, "L2 缓存", "全 GPU 共享 · 几十 MB · 跨内核有效", "#F3E9F1", PURPLE),
        (0.46, 0.54, "设备显存 HBM / GDDR", "8~192 GB · 带宽数百 GB/s~数 TB/s", "#FFF0D9", ORANGE),
    ]
    for i, (y, w, name, desc, fc, ec) in enumerate(levels):
        x = 0.5 - w / 2
        c.box(x, y, w, 0.085, fc, ec, f"level{i}", lw=1.7)
        c.text(0.5, y + 0.055, name, 10.5, "bold", ec)
        c.text(0.5, y + 0.018, desc, 8.8, "normal", DARK)
    c.text(0.93, 0.63, "容量 ↑", 9.5, "bold", ORANGE, rotation=90)
    c.text(0.06, 0.63, "速度 ↑", 9.5, "bold", GREEN, rotation=90)
    c.box(0.11, 0.30, 0.78, 0.10, "#F7F9FB", GRAY, "foot")
    c.text(0.50, 0.35, "注意：全局内存地址 ≠ 每次都访问片外显存，读取可能命中 L2（屋顶线口径要一致）",
           9.4, "normal", DARK)
    c.save("memory_hierarchy.png")


# ---------- 图 5：三类瓶颈判定 ----------
def fig_bottleneck_decision():
    c = Canvas(10.5, 6.0)
    c.box(0.34, 0.83, 0.32, 0.085, "#DCEBFA", BLUE, "start", lw=1.8)
    c.text(0.50, 0.873, "开始：线程块数 ≥ 4×SM？", 10.5, "bold", BLUE)
    c.arrow((0.50, 0.782), (0.50, 0.832), BLUE)
    c.box(0.34, 0.70, 0.32, 0.075, "#F7F9FB", GRAY, "check", radius=0.008)
    c.text(0.50, 0.737, "每块几百个线程？", 10, "normal", DARK)
    c.arrow((0.19, 0.585), (0.34, 0.737), RED)
    c.text(0.265, 0.705, "否", 9.5, "bold", RED)
    c.arrow((0.80, 0.585), (0.66, 0.737), GREEN)
    c.text(0.755, 0.675, "是", 9.5, "bold", GREEN)
    c.box(0.05, 0.47, 0.28, 0.11, "#FCEDED", RED, "latency", lw=1.8)
    c.text(0.19, 0.545, "Latency-Bound", 11, "bold", RED)
    c.text(0.19, 0.505, "并行度不够 → 加线程块", 8.8, "normal", DARK)
    c.box(0.66, 0.47, 0.29, 0.11, "#DCEBFA", BLUE, "ai", lw=1.8)
    c.text(0.805, 0.545, "算算术强度 AI", 10.5, "bold", BLUE)
    c.text(0.805, 0.505, "对比同一层级的 ops:byte", 8.6, "normal", DARK)
    c.arrow((0.45, 0.335), (0.72, 0.47), ORANGE)
    c.text(0.51, 0.415, "AI < 比值", 9, "bold", ORANGE)
    c.arrow((0.89, 0.335), (0.89, 0.47), PURPLE)
    c.text(0.93, 0.415, "AI > 比值", 8.4, "bold", PURPLE)
    c.box(0.20, 0.22, 0.34, 0.11, "#FFF0D9", ORANGE, "mem", lw=1.8)
    c.text(0.37, 0.295, "Memory-Bound", 11, "bold", ORANGE)
    c.text(0.37, 0.255, "搬数据受限 → 提高数据复用", 8.6, "normal", DARK)
    c.box(0.66, 0.22, 0.29, 0.11, "#F3E9F1", PURPLE, "comp", lw=1.8)
    c.text(0.805, 0.295, "Compute-Bound", 10.5, "bold", PURPLE)
    c.text(0.805, 0.255, "算力受限 → 更大矩阵", 8.6, "normal", DARK)
    c.box(0.10, 0.055, 0.80, 0.10, "#F7F9FB", GRAY, "foot")
    c.text(0.50, 0.105, "屋顶线只画后两道墙；Latency-Bound 是它画不出来的第三类瓶颈", 9.6, "bold", DARK)
    c.save("bottleneck_decision.png")


if __name__ == "__main__":
    fig_matmul()
    fig_hbm_gddr()
    fig_warp_latency()
    fig_memory_hierarchy()
    fig_bottleneck_decision()
