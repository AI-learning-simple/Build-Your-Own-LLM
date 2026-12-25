#!/usr/bin/env python3
"""生成 7.1 节的数值反向传播计算图。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FONT_CANDIDATES = [
    "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC",
    "WenQuanYi Micro Hei", "Source Han Sans SC", "Arial Unicode MS",
]
available = {font.name for font in fm.fontManager.ttflist}
font = next((name for name in FONT_CANDIDATES if name in available), "DejaVu Sans")
plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})

# 使用 7.1 节的固定参数，直接由前向值生成梯度和热图。
embedding = torch.tensor([
    [0.2, -0.3, 0.5], [0.8, 0.4, -0.1], [0.6, 0.1, 0.7], [-0.2, 0.9, 0.3],
], dtype=torch.float64)
context = torch.tensor([1, 2])
target = 3
W1 = torch.tensor([
    [0.49671415, -0.13826430, 0.64768854, 1.52302986, -0.23415337, -0.23413696],
    [1.57921282, 0.76743473, -0.46947439, 0.54256004, -0.46341769, -0.46572975],
    [0.24196227, -1.91328024, -1.72491783, -0.56228753, -1.01283112, 0.31424733],
    [-0.90802408, -1.41230370, 1.46564877, -0.22577630, 0.06752820, -1.42474819],
    [-0.54438272, 0.11092259, -1.15099358, 0.37569802, -0.60063869, -0.29169375],
], dtype=torch.float64)
W2 = torch.tensor([
    [-0.60170661, 1.85227818, -0.01349722, -1.05771093, 0.82254491],
    [-1.22084365, 0.20886360, -1.95967012, -1.32818605, 0.19686124],
    [0.73846658, 0.17136828, -0.11564828, -0.30110370, -1.47852199],
    [-0.71984421, -0.46063877, 1.05712223, 0.34361829, -1.76304016],
], dtype=torch.float64)

x = embedding[context].flatten()
pre1 = W1 @ x  # 两层偏置均为 0
h = pre1.relu()
logits = W2 @ h
p = logits.softmax(dim=0)
loss = -p[target].log()

logits_grad = p.clone()
logits_grad[target] -= 1
W2_grad = torch.outer(logits_grad, h)
h_grad = W2.T @ logits_grad
relu_mask = pre1 > 0
pre1_grad = h_grad * relu_mask
W1_grad = torch.outer(pre1_grad, x)
x_grad = W1.T @ pre1_grad
embedding_grad = torch.zeros_like(embedding)
embedding_grad.index_add_(0, context, x_grad.reshape(len(context), -1))

fig = plt.figure(figsize=(16, 10), dpi=170, constrained_layout=True)
grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])
ax = fig.add_subplot(grid[0, :])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

nodes = [
    (0.093, "x\n6 维", x, x_grad),
    (0.263, "pre1\n5 维", pre1, pre1_grad),
    (0.433, "h = ReLU(pre1)\n5 维", h, h_grad),
    (0.603, "logits\n4 维", logits, logits_grad),
    (0.773, "p = softmax\n4 维", p, None),
    (0.926, "Loss\n标量", loss.reshape(1), torch.ones_like(loss).reshape(1)),
]
widths = [0.125, 0.125, 0.125, 0.125, 0.125, 0.09]
box_pad = 0.006
arrow_gap = 0.004

def compact(values):
    return "[" + ", ".join("0.00" if abs(v) < 0.005 else f"{v:.2f}" for v in values) + "]"

for position, (x_pos, title, forward, backward) in enumerate(nodes):
    width = widths[position]
    box = FancyBboxPatch(
        (x_pos - width / 2, 0.58), width, 0.27,
        boxstyle=f"round,pad={box_pad}", facecolor="#E8F1FA", edgecolor="#356A9A", linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(x_pos, 0.78, title, ha="center", va="center", fontsize=10.5, weight="bold")
    ax.text(x_pos, 0.655, compact(forward), ha="center", va="center", fontsize=8.2)
    if backward is not None:
        grad_color = "#B33A3A" if backward.any() else "#777777"
        ax.text(x_pos, 0.39, f"梯度\n{compact(backward)}", ha="center", va="center",
                fontsize=8.1, color=grad_color)

for i, (left, right) in enumerate(zip(nodes[:-1], nodes[1:])):
    x_left, x_right = left[0], right[0]
    start = x_left + widths[i] / 2 + box_pad + arrow_gap
    end = x_right - widths[i + 1] / 2 - box_pad - arrow_gap
    ax.add_patch(FancyArrowPatch((start, 0.72), (end, 0.72),
                                 arrowstyle="-|>", mutation_scale=14, color="#356A9A", linewidth=1.7))
    ax.add_patch(FancyArrowPatch((end, 0.45), (start, 0.45),
                                 arrowstyle="-|>", mutation_scale=14, color="#B33A3A", linewidth=1.7))

ax.text(0.02, 0.90, "前向：数值从输入流向 Loss", color="#356A9A", fontsize=12, weight="bold")
ax.text(0.02, 0.27, "反向：梯度从 Loss 流回输入", color="#B33A3A", fontsize=12, weight="bold")
ax.text(0.335, 0.29, f"ReLU 掩码 = {relu_mask.int().tolist()}\n后三条路径被截断",
        ha="center", va="center", fontsize=10, color="#555555",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F2F2F2", "edgecolor": "#999999"})

cmap = "RdBu_r"
limit = max(grad.abs().max().item() for grad in (W2_grad, W1_grad, embedding_grad))
norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

def heatmap(axis, data, title, rows, cols):
    image = axis.imshow(data, cmap=cmap, norm=norm, aspect="auto")
    axis.set_title(title, fontsize=11, weight="bold")
    axis.set_xticks(range(len(cols)), cols)
    axis.set_yticks(range(len(rows)), rows)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j].item()
            label = "0.00" if value == 0 else f"{value:.2f}"
            axis.text(j, i, label, ha="center", va="center", fontsize=7.7,
                      color="white" if abs(value) > 1.25 else "black")
    return image

ax_w2 = fig.add_subplot(grid[1, 0])
heatmap(ax_w2, W2_grad, "W2_grad = logits_grad 与 h 的外积", ["I", "love", "AI", "today"], [f"h{i}" for i in range(5)])
ax_w1 = fig.add_subplot(grid[1, 1])
heatmap(ax_w1, W1_grad, "W1_grad = pre1_grad 与 x 的外积", [f"pre{i}" for i in range(5)], [f"x{i}" for i in range(6)])
ax_emb = fig.add_subplot(grid[1, 2])
image = heatmap(ax_emb, embedding_grad, "x_grad 拆回 Embedding 各行", ["I", "love", "AI", "today"], ["d0", "d1", "d2"])
fig.colorbar(image, ax=[ax_w2, ax_w1, ax_emb], shrink=0.82, label="梯度值")

output = Path(__file__).resolve().parent / "backprop_numeric_flow.png"
fig.savefig(output, bbox_inches="tight")
print(f"saved to {output}")
