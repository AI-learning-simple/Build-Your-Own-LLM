#!/usr/bin/env python3
"""第 10、11 章配图共用的绘图工具。

坐标单位就是英寸（画布 w×h 英寸，坐标轴铺满整张图），所以正方形一定画成正方形。
save() 会先做程序化几何自检（文字之间、文字与图形两组），通过后再输出并裁掉多余白边。
图本身不画总标题：标题和说明已经在正文里。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

FONT_CANDIDATES = ["PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Source Han Sans SC"]
FONT_PATHS = ["/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/STHeiti Light.ttc", "C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
for _p in FONT_PATHS:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
_available = {f.name for f in fm.fontManager.ttflist}
_font = next((n for n in FONT_CANDIDATES if n in _available), None)
if _font is None:
    _installed = next((p for p in FONT_PATHS if Path(p).exists()), None)
    _font = fm.FontProperties(fname=_installed).get_name() if _installed else "DejaVu Sans"
plt.rcParams["font.family"] = _font
plt.rcParams["axes.unicode_minus"] = False

ASSETS = Path(__file__).resolve().parent

BLUE = "#4C78A8"
GREEN = "#54A24B"
ORANGE = "#F58518"
PURPLE = "#B279A2"
RED = "#E45756"
GRAY = "#8494A3"
DARK = "#2F3438"
MID = "#5B6770"
BLUE_BG = "#EAF2FB"
GREEN_BG = "#E7F3E5"
ORANGE_BG = "#FFF0D9"
PURPLE_BG = "#F3E9F1"
RED_BG = "#FBE4E3"
GRAY_BG = "#ECEFF2"
# 「第 i 份」固定用同一组颜色，跨图一致
SHARD = [ORANGE, GREEN, PURPLE, RED]


class Canvas:
    def __init__(self, w, h, dpi=170):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h), dpi=dpi)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.texts = []
        self.rects = []

    def text(self, x, y, s, size=10, weight="normal", color=DARK, name=None,
             ha="center", va="center", rotation=0):
        artist = self.ax.text(x, y, s, fontsize=size, weight=weight, color=color,
                              ha=ha, va=va, rotation=rotation, zorder=6)
        self.texts.append((name or s.replace("\n", "|")[:24], artist))
        return artist

    def box(self, x, y, w, h, fc, ec, name=None, lw=1.4, radius=0.08, z=1, ls="-"):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.0,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
        self.ax.add_patch(p)
        self.rects.append((name or f"box{len(self.rects)}", p))
        return p

    def rect(self, x, y, w, h, fc, ec, name=None, lw=1.0, z=2, ls="-", hatch=None):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
                      linestyle=ls, zorder=z, hatch=hatch)
        self.ax.add_patch(p)
        self.rects.append((name or f"rect{len(self.rects)}", p))
        return p

    def cell(self, x, y, w, h, label, fc, ec, tc=DARK, size=9, weight="normal",
             lw=1.0, z=2, ls="-", hatch=None, name=None):
        """带居中文字的矩形。"""
        nm = name or f"{label.replace(chr(10), '|')}@{x:.2f},{y:.2f}"
        self.rect(x, y, w, h, fc, ec, name=nm, lw=lw, z=z, ls=ls, hatch=hatch)
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size, weight=weight, color=tc, name=nm + "_t")

    def arrow(self, xy, xytext, color=MID, lw=1.5, style="-|>", z=5):
        self.ax.annotate("", xy=xy, xytext=xytext,
                         arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                         shrinkA=0, shrinkB=0), zorder=z)

    def line(self, x0, y0, x1, y1, color=GRAY, lw=1.0, ls="-", z=3):
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")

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
                if (tb.x0 < sb.x0 - 1 or tb.x1 > sb.x1 + 1 or tb.y0 < sb.y0 - 1 or tb.y1 > sb.y1 + 1):
                    problems.append(f"[文字溢出所属框] {tn}")
        fb = self.fig.bbox
        for tn, tb in tboxes:
            if tb.x0 < fb.x0 - 1 or tb.x1 > fb.x1 + 1 or tb.y0 < fb.y0 - 1 or tb.y1 > fb.y1 + 1:
                problems.append(f"[文字超出画布] {tn}")
        if problems:
            print(f"{filename} 自检未通过：")
            for p in problems[:30]:
                print("  -", p)
            raise SystemExit(1)

        out = ASSETS / filename
        self.fig.savefig(out, facecolor="white")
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
