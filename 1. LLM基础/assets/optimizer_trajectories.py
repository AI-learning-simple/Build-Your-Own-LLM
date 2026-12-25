#!/usr/bin/env python3
"""生成 8.1 节的优化器轨迹与学习率调度图。"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import torch

FONT_CANDIDATES = ["PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Source Han Sans SC", "Arial Unicode MS", "STHeiti"]
FONT_PATHS = ["/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/STHeiti Light.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc", "C:/Windows/Fonts/msyh.ttc"]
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


def loss_fn(w):
    return 10 * w[..., 0] ** 2 + 0.1 * w[..., 1] ** 2


def grad_fn(w):
    return torch.stack((20 * w[0], 0.2 * w[1]))


def run_gd(steps=30, lr=0.05):
    w = torch.tensor([1.0, 1.0], dtype=torch.float64)
    path = [w]
    for _ in range(steps):
        w = w - lr * grad_fn(w)
        path.append(w)
    return torch.stack(path)


def run_momentum(steps=30, lr=0.05, momentum=0.9):
    w = torch.tensor([1.0, 1.0], dtype=torch.float64)
    velocity = torch.zeros_like(w)
    path = [w]
    for _ in range(steps):
        velocity = momentum * velocity - lr * grad_fn(w)
        w = w + velocity
        path.append(w)
    return torch.stack(path)


def run_adam(steps=30, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
    w = torch.tensor([1.0, 1.0], dtype=torch.float64)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    path = [w]
    for t in range(1, steps + 1):
        grad = grad_fn(w)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        w = w - lr * m_hat / (v_hat.sqrt() + eps)
        path.append(w)
    return torch.stack(path)


def lr_schedule(step, total_steps=1000, warmup_steps=100, peak_lr=1e-3):
    if step < warmup_steps:
        return peak_lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return peak_lr * 0.5 * (1 + math.cos(math.pi * progress))

paths = [
    ("GD（lr=0.05）", run_gd(), "#1F77B4", (10, -16), 5),
    ("Momentum（lr=0.05）", run_momentum(), "#D95F02", (12, -14), 3),
    ("Adam（lr=0.01）", run_adam(), "#2E8B57", (-16, -20), 4),
]

fig, (ax_path, ax_lr) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=170, constrained_layout=True)
axis = torch.linspace(-1.1, 1.1, 500, dtype=torch.float64)
W0, W1 = torch.meshgrid(axis, axis, indexing="xy")
loss = 10 * W0 ** 2 + 0.1 * W1 ** 2
levels = torch.logspace(math.log10(0.002), math.log10(12), 18, dtype=torch.float64).tolist()
contours = ax_path.contour(W0, W1, loss, levels=levels, cmap="Greys", linewidths=0.8)
ax_path.clabel(contours, levels=levels[::3], inline=True, fontsize=7, fmt="%.2g")

endpoint_labels = []
for name, path, color, offset, z in paths:
    ax_path.plot(path[:, 0], path[:, 1], "-o", color=color, linewidth=2.1,
                 markersize=3.2, label=name, zorder=z)
    final = path[-1]
    annotation = ax_path.annotate(
        f"({final[0]:.3f}, {final[1]:.3f})", final, xytext=offset,
        textcoords="offset points", fontsize=8, color=color, zorder=6,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
    )
    endpoint_labels.append((name, path, annotation))

ax_path.scatter([0], [0], marker="*", s=170, color="#FFD23F", edgecolor="black", zorder=5, label="最小值")
ax_path.set(xlabel="w0（陡峭方向）", ylabel="w1（平缓方向）",
            title="30 步更新：L = 10w0² + 0.1w1²")
ax_path.set_aspect("equal")
ax_path.grid(alpha=0.2)
ax_path.legend(fontsize=8.5, loc="lower left")

steps = range(1000)
rates = [lr_schedule(step) for step in steps]
ax_lr.plot(steps, rates, color="#6A3D9A", linewidth=2.5)
ax_lr.fill_between(steps[:101], rates[:101], alpha=0.22, color="#4C78A8", label="线性 Warmup")
ax_lr.fill_between(steps[100:], rates[100:], alpha=0.18, color="#F58518", label="Cosine 衰减")
ax_lr.axvline(100, color="#555555", linestyle="--", linewidth=1)
ax_lr.scatter([0, 50, 100, 300, 600, 999], [lr_schedule(x) for x in [0, 50, 100, 300, 600, 999]],
              color="#6A3D9A", zorder=3)
ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
ax_lr.set(xlabel="训练步数", ylabel="学习率",
          title="Warmup + Cosine 衰减（峰值学习率 = 1e-3）")
ax_lr.grid(alpha=0.25)
ax_lr.legend()


fig.canvas.draw()
renderer = fig.canvas.get_renderer()
legend_box = ax_path.get_legend().get_window_extent(renderer=renderer)
problems = []
for name, path, annotation in endpoint_labels:
    box = annotation.get_window_extent(renderer=renderer)
    for px, py in ax_path.transData.transform(path):
        if box.x0 - 2 <= px <= box.x1 + 2 and box.y0 - 2 <= py <= box.y1 + 2:
            problems.append(f"{name} 的终点标注压住了轨迹")
            break
    if (box.x0 < legend_box.x1 and legend_box.x0 < box.x1 and
            box.y0 < legend_box.y1 and legend_box.y0 < box.y1):
        problems.append(f"{name} 的终点标注与图例重叠")
if problems:
    print("自检未通过：")
    for problem in problems:
        print("  -", problem)
    raise SystemExit(1)
print("自检通过：3 个终点标注均未压住轨迹或图例")

output = Path(__file__).resolve().parent / "optimizer_trajectories.png"
fig.savefig(output, bbox_inches="tight")
print(f"saved to {output}")
