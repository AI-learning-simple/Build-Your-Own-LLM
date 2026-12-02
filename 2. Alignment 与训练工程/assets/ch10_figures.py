#!/usr/bin/env python3
"""第 10 章配图：三种并行的切法、ZeRO 各阶段每卡显存、流水线气泡。

ZeRO 图里的数字由公式直接算出（1B 参数、4 卡），并与正文表格 16 / 7 / 5.5 / 4 GB 对照断言。
"""
from figlib import *


def fig_parallel_split():
    c = Canvas(12.8, 4.6)
    X0, PW, STEP = 0.3, 3.9, 4.25
    heads = ["数据并行 DP：拆数据", "张量并行 TP：拆层内矩阵", "流水线并行 PP：拆层"]
    for i, h in enumerate(heads):
        X = X0 + i * STEP
        c.box(X, 0.15, PW, 4.3, "#FFFFFF", GRAY, name=f"panel{i}", lw=1.2, radius=0.1)
        c.text(X + PW / 2, 4.12, h, 12, "bold", DARK)

    # ---- DP ----
    X = X0 + 0.0 * STEP
    for k in range(4):
        cx = X + 0.1 + k * 0.95
        c.text(cx + 0.425, 3.68, f"卡 {k}", 9.5, color=MID)
        c.box(cx, 1.5, 0.85, 2.0, GRAY_BG, GRAY, name=f"dp_card{k}", lw=1.0, radius=0.06)
        c.cell(cx + 0.08, 2.3, 0.69, 1.0, "完整\n模型", BLUE_BG, BLUE, size=9.5)
        c.cell(cx + 0.08, 1.62, 0.69, 0.5, f"数据 {k + 1}", SHARD[k], SHARD[k], tc="white", size=9, weight="bold")
    c.arrow((X + 0.1 + 0.425, 1.32), (X + 0.1 + 3 * 0.95 + 0.425, 1.32), color=MID, style="<|-|>")
    c.text(X + PW / 2, 1.05, "All-Reduce：梯度求和取平均", 9.5, color=MID)
    c.text(X + PW / 2, 0.55, "代价：每卡都要装下完整模型", 10, "bold", RED)

    # ---- TP ----
    X = X0 + 1 * STEP
    c.text(X + PW / 2, 3.72, "一层的权重 W，按列切成 4 段", 9.5, color=MID)
    for k in range(4):
        sx = X + 0.45 + k * 0.75
        c.cell(sx, 1.85, 0.7, 1.7, f"第 {k + 1} 段", SHARD[k], SHARD[k], tc="white", size=9.5, weight="bold")
        c.text(sx + 0.35, 1.62, f"卡 {k}", 9.5, color=MID)
    c.text(X + PW / 2, 1.1, "各卡算出输出 Y 的一部分，\n再拼接（或求和）", 9.5, color=MID)
    c.text(X + PW / 2, 0.55, "代价：每层都要通信", 10, "bold", RED)

    # ---- PP ----
    X = X0 + 2 * STEP
    lab = ["层 1–10", "层 11–20", "层 21–30", "层 31–40"]
    for k in range(4):
        sx = X + 0.14 + k * 0.96
        c.text(sx + 0.39, 3.55, f"卡 {'ABCD'[k]}", 9.5, color=MID)
        c.cell(sx, 2.35, 0.78, 1.0, lab[k].replace(" ", "\n", 1), SHARD[k], SHARD[k], tc="white", size=9, weight="bold")
        if k < 3:
            c.arrow((sx + 0.95, 2.85), (sx + 0.79, 2.85), color=MID)
    c.text(X + PW / 2, 1.85, "批次拆成微批次，依次流过各段", 9.5, color=MID)
    c.text(X + PW / 2, 1.5, "前向传激活，反向传激活梯度", 9.5, color=MID)
    c.text(X + PW / 2, 0.55, "代价：启动与排空时有气泡", 10, "bold", RED)
    c.save("parallel_split.png")


def fig_zero_stages():
    P, N = 1.0, 4   # 1B 参数、4 卡，单位 GB（每 1B 参数 × 每参数字节数）
    rows = [("普通 DP", 2, 2, 12),
            ("ZeRO-1", 2, 2, 12 / N),
            ("ZeRO-2", 2, 2 / N, 12 / N),
            ("ZeRO-3", 2 / N, 2 / N, 12 / N)]
    totals = [sum(r[1:]) for r in rows]
    assert totals == [16, 7, 5.5, 4], totals    # 与正文表格一致

    S = 0.46                     # 英寸 / GB
    c = Canvas(10.4, 5.1)
    ox, oy, bh, gap = 1.75, 0.95, 0.62, 0.32
    segs = [("参数 2P", BLUE, "#FFFFFF"), ("梯度 2P", GREEN, "#FFFFFF"), ("主权重+Adam 状态 12P", ORANGE, "#FFFFFF")]
    # 图例
    lx = 1.75
    for nm, col, _ in segs:
        c.rect(lx, 4.72, 0.22, 0.22, col, col, name=f"lg_{nm}")
        c.text(lx + 0.3, 4.83, nm, 9.5, ha="left")
        lx += 0.5 + 0.105 * len(nm) + (0.2 if "Adam" in nm else 0)
    for r, (nm, a, b, d) in enumerate(rows):
        y = oy + (3 - r) * (bh + gap)
        c.text(ox - 0.15, y + bh / 2, nm, 11, "bold", ha="right")
        x = ox
        for (sn, col, _), v in zip(segs, (a, b, d)):
            w = v * S
            c.cell(x, y, w, bh, f"{v:g}", col, "#FFFFFF", tc="white", size=10 if w > 0.35 else 8, weight="bold", lw=1.2)
            x += w
        c.text(x + 0.12, y + bh / 2, f"= {totals[r]:g} GB", 11, "bold", ha="left")
    c.text(ox, 0.45, "1B 参数、4 卡时每卡持久状态（GB），不含激活、通信缓冲与 ZeRO-3 前向/反向的临时聚合", 9.5, color=MID, ha="left")
    c.save("zero_stages.png")


def fig_pipeline_bubble():
    p, m = 4, 4
    slots = m + p - 1            # 7 个时间格
    cw, ch = 0.62, 0.55
    ox, oy = 1.3, 1.15
    c = Canvas(7.4, 3.9)
    for s in range(p):
        y = oy + (p - 1 - s) * (ch + 0.08)
        c.text(ox - 0.15, y + ch / 2, f"阶段 {s + 1}", 10, ha="right")
        for t in range(slots):
            x = ox + t * (cw + 0.05)
            mb = t - s
            if 0 <= mb < m:
                c.cell(x, y, cw, ch, f"{mb + 1}", SHARD[mb], SHARD[mb], tc="white", size=11, weight="bold")
            else:
                c.cell(x, y, cw, ch, "", GRAY_BG, GRAY, ls="--", lw=0.9)
    xe = ox + slots * (cw + 0.05)
    c.arrow((xe - 0.05, 0.85), (ox, 0.85), color=MID)
    c.text((ox + xe) / 2, 0.58, "时间", 10, color=MID)
    c.cell(ox, 3.62, 0.38, 0.22, "", SHARD[0], SHARD[0], name="lg1")
    c.text(ox + 0.48, 3.73, "数字 = 第几个微批次（前向）", 9.5, ha="left")
    c.cell(ox + 3.1, 3.62, 0.38, 0.22, "", GRAY_BG, GRAY, ls="--", name="lg2")
    c.text(ox + 3.58, 3.73, "灰色虚线格 = 气泡（空闲）", 9.5, ha="left", color=MID)
    c.save("pipeline_bubble.png")
    idle = p * slots - p * m
    print(f"   气泡格 {idle}/{p * slots} = {idle / (p * slots):.1%}（(p-1)/(m+p-1) = {(p - 1) / (m + p - 1):.1%}）")


if __name__ == "__main__":
    fig_parallel_split()
    fig_zero_stages()
    fig_pipeline_bubble()
