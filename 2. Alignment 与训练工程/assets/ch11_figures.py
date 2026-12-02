#!/usr/bin/env python3
"""第 11 章前半（推理机制）配图：KV Cache 重算对比与单步流程、连续批处理时间表、分页注意力、
仿射量化映射、温度/Top-k/Top-p 对分布的作用。

图中的数字全部在脚本里由公式算出，并与正文对照断言。
"""
import math

from figlib import *


# ---------------------------------------------------------------- KV Cache：有无缓存
def fig_kv_cache_steps():
    prompt, steps = 3, 4
    npos = prompt + steps - 1                  # 最终 6 个位置
    cw, ch, gx, gy = 0.56, 0.46, 0.05, 0.07
    c = Canvas(11.6, 4.9)

    def panel(ox, use_cache, title):
        c.text(ox + 2.6, 4.55, title, 11.5, "bold")
        gridx = ox + 1.75
        for j in range(npos):
            c.text(gridx + j * (cw + gx) + cw / 2, 4.12, f"位置 {j + 1}", 8.5, color=MID)
        computed = 0
        for s in range(steps):
            y = 3.35 - s * (ch + gy) - 0.0
            lab = "第 1 步（预填充）" if s == 0 else f"第 {s + 1} 步"
            c.text(ox + 1.65, y + ch / 2, lab, 9.5, ha="right")
            exist = prompt + s                  # 本步输入已经存在的位置数
            for j in range(npos):
                x = gridx + j * (cw + gx)
                if j >= exist:
                    c.cell(x, y, cw, ch, "", "#FFFFFF", GRAY, ls="--", lw=0.8)
                elif use_cache and s > 0 and j < exist - 1:
                    c.cell(x, y, cw, ch, "缓存", GRAY_BG, GRAY, tc=MID, size=8.5)
                else:
                    c.cell(x, y, cw, ch, "算", ORANGE, ORANGE, tc="white", size=9.5, weight="bold")
                    computed += 1
        return computed

    n_no = panel(0.2, False, "没有 KV Cache：每步整段重算")
    n_yes = panel(5.85, True, "有 KV Cache：只算新位置")
    assert (n_no, n_yes) == (3 + 4 + 5 + 6, 3 + 1 + 1 + 1)
    c.text(0.2 + 1.75, 1.2, f"共算 {n_no} 个位置", 11, "bold", RED, ha="left")
    c.text(5.85 + 1.75, 1.2, f"共算 {n_yes} 个位置", 11, "bold", GREEN, ha="left")
    c.cell(1.95, 0.35, 0.4, 0.26, "", ORANGE, ORANGE, name="lg_a")
    c.text(2.45, 0.48, "本步重新计算该位置的 K、V", 9.5, ha="left")
    c.cell(5.15, 0.35, 0.4, 0.26, "", GRAY_BG, GRAY, name="lg_b")
    c.text(5.65, 0.48, "直接读缓存，不重算", 9.5, ha="left")
    c.cell(8.0, 0.35, 0.4, 0.26, "", "#FFFFFF", GRAY, ls="--", name="lg_c")
    c.text(8.5, 0.48, "尚未生成", 9.5, ha="left")
    c.save("kv_cache_steps.png")


# ---------------------------------------------------------------- KV Cache：一步解码
def fig_kv_cache_decode_step():
    c = Canvas(12.6, 4.8)
    Y0, H = 0.2, 4.0
    cards = [(0.2, 2.45), (2.95, 3.55), (6.8, 3.4), (10.5, 1.9)]
    heads = ["① 为新位置算 q、k、v", "② 把 k、v 追加到缓存", "③ 用 q 对缓存做注意力", "④ 交给下一层"]
    for (x, w), h in zip(cards, heads):
        c.box(x, Y0, w, H, "#FFFFFF", GRAY, name=f"card_{h[:1]}", lw=1.2, radius=0.1)
        c.text(x + w / 2, Y0 + H - 0.3, h, 10.5, "bold")
    for i in range(3):
        xr = cards[i][0] + cards[i][1]
        c.arrow((cards[i + 1][0] - 0.03, Y0 + H / 2), (xr + 0.03, Y0 + H / 2), color=MID)

    # ① q k v
    x, w = cards[0]
    for k, (nm, col) in enumerate([("q", BLUE), ("k", ORANGE), ("v", ORANGE)]):
        c.cell(x + 0.35, 2.95 - k * 0.8, 0.9, 0.55, nm, col, col, tc="white", size=12, weight="bold")
    c.text(x + 1.75, 2.45, "只有\n1 个位置", 9, color=MID)
    c.text(x + w / 2, 0.8, "q [H,1,d]\nk、v [H_kv,1,d]", 8.8, color=MID)

    # ② 缓存
    x, w = cards[1]
    c.text(x + w / 2, 3.45, "K 缓存（本层）", 9.5, color=MID)
    c.text(x + w / 2, 2.2, "V 缓存（本层）", 9.5, color=MID)
    cw = 0.52
    for row, (nm, y) in enumerate([("k", 2.75), ("v", 1.5)]):
        for i in range(4):
            c.cell(x + 0.18 + i * (cw + 0.04), y, cw, 0.5, f"{nm}{i + 1}", GRAY_BG, GRAY, tc=MID, size=9)
        c.cell(x + 0.18 + 4 * (cw + 0.04), y, cw, 0.5, f"{nm}{5}", ORANGE, ORANGE, tc="white", size=9, weight="bold")
    c.text(x + 0.18 + 4 * (cw + 0.04) + cw / 2, 1.3, "新追加", 9, color=ORANGE, weight="bold")
    c.text(x + w / 2, 0.55, "缓存 [H_kv,T,d]，T 每步 +1", 8.8, color=MID)

    # ③ 注意力
    x, w = cards[2]
    steps = [("q · K^T / √d", "分数 [H,1,T]", 2.95), ("softmax", "权重 [H,1,T]", 1.95), ("× 全部 V，加权求和", "结果 [H,1,d]", 0.95)]
    for k, (a, b, y) in enumerate(steps):
        c.cell(x + 0.3, y, 2.8, 0.55, a, BLUE_BG, BLUE, size=9.5)
        c.text(x + 1.7, y - 0.17, b, 8.3, color=MID)

    # ④ 输出
    x, w = cards[3]
    c.cell(x + 0.3, 2.45, 1.3, 0.8, "本层输出\n[H,1,d]", GREEN_BG, GREEN, size=9.5)
    c.text(x + w / 2, 1.55, "最后一层 →\n输出层 → 概率\n→ 采样下一词元", 9, color=MID)
    c.save("kv_cache_decode_step.png")


# ---------------------------------------------------------------- 连续批处理
def fig_continuous_batching():
    # 与正文表格一致：A 需 1 步，B 需 4 步，C、D 各 1 步；槽位数 2
    static = [("A1", "B1"), (None, "B2"), (None, "B3"), (None, "B4"), ("C1", "D1")]
    cont = [("A1", "B1"), ("C1", "B2"), ("D1", "B3"), (None, "B4"), None]
    col = {"A": ORANGE, "B": BLUE, "C": GREEN, "D": PURPLE}
    cw, ch, gy = 1.0, 0.55, 0.08
    c = Canvas(7.6, 5.1)

    def panel(ox, rows, title, total):
        c.text(ox + 1.2, 4.7, title, 11.5, "bold")
        for s, nm in enumerate(["槽 1", "槽 2"]):
            c.text(ox + 0.85 + s * (cw + 0.08) + cw / 2, 4.28, nm, 9.5, color=MID)
        for t, row in enumerate(rows):
            y = 3.55 - t * (ch + gy)
            c.text(ox + 0.65, y + ch / 2, f"第 {t + 1} 步", 9.5, ha="right")
            if row is None:
                c.text(ox + 0.85 + cw + 0.04, y + ch / 2, "全部完成", 10, "bold", GREEN)
                continue
            for s, v in enumerate(row):
                x = ox + 0.85 + s * (cw + 0.08)
                if v is None:
                    c.cell(x, y, cw, ch, "空", GRAY_BG, GRAY, tc=MID, ls="--", lw=0.9, size=9)
                else:
                    c.cell(x, y, cw, ch, v, col[v[0]], col[v[0]], tc="white", size=10.5, weight="bold")
        c.text(ox + 1.2, 0.5, total, 10.5, "bold", RED if "5" in total else GREEN)

    panel(0.2, static, "静态批处理", "整体需要 5 步")
    panel(3.7, cont, "连续批处理", "整体只需 4 步")
    c.text(3.8, 0.12, "请求 A、B 在第 1 步到达（各需 1、4 步）；C、D 在第 2 步前到达（各需 1 步）", 8.8, color=MID)
    c.save("continuous_batching.png")


# ---------------------------------------------------------------- 分页注意力
def fig_paged_attention():
    c = Canvas(12.0, 4.7)
    X, Y = BLUE, ORANGE
    # 页表
    c.text(2.15, 4.35, "页表：逻辑块 → 物理块", 11.5, "bold")
    heads = ["请求", "逻辑块", "物理块"]
    cw = 1.2
    for j, h in enumerate(heads):
        c.cell(0.3 + j * (cw + 0.05), 3.65, cw, 0.5, h, GRAY_BG, GRAY, size=10, weight="bold")
    table = [("X", 0, 7, X), ("X", 1, 2, X), ("Y", 0, 5, Y)]
    for r, (q, lb, pb, col) in enumerate(table):
        y = 3.05 - r * 0.58
        c.cell(0.3, y, cw, 0.5, q, col, col, tc="white", size=11, weight="bold")
        c.cell(0.3 + cw + 0.05, y, cw, 0.5, str(lb), "#FFFFFF", col, size=11)
        c.cell(0.3 + 2 * (cw + 0.05), y, cw, 0.5, str(pb), "#FFFFFF", col, size=11, weight="bold")
    c.text(2.15, 1.15, "每块 4 个词元；块在显存里\n不必连续，查表即可", 9.2, color=MID)

    # 物理显存
    c.text(8.35, 4.35, "物理显存（8 个块）", 11.5, "bold")
    fill = {7: ("X", 4, X, [0, 1, 2, 3]), 2: ("X", 2, X, [4, 5]), 5: ("Y", 3, Y, [0, 1, 2])}
    bw, bh = 1.45, 1.25
    for n in range(8):
        r, k = divmod(n, 4)
        bx, by = 5.1 + k * (bw + 0.12), 2.65 - r * (bh + 0.45)
        owner = fill.get(n)
        c.box(bx, by, bw, bh, "#FFFFFF" if owner else "#FAFAFA", owner[2] if owner else GRAY,
              name=f"blk{n}", lw=1.8 if owner else 0.9, radius=0.06, ls="-" if owner else "--")
        c.text(bx + bw / 2, by + bh - 0.2, f"物理块 {n}", 9, "bold" if owner else "normal", owner[2] if owner else MID)
        for s in range(4):
            sx = bx + 0.1 + s * 0.33
            if owner and s < len(owner[3]):
                c.cell(sx, by + 0.2, 0.3, 0.5, f"{owner[0]}{owner[3][s]}", owner[2], owner[2], tc="white", size=8.2, weight="bold")
            else:
                c.cell(sx, by + 0.2, 0.3, 0.5, "", GRAY_BG, GRAY, ls="--", lw=0.7, name=f"empty{n}_{s}")
        if owner:
            note = "已满" if len(owner[3]) == 4 else f"空 {4 - len(owner[3])} 格"
            c.text(bx + bw / 2, by + 0.07, note, 8.2, color=MID, va="center")
    c.text(8.35, 0.28, "X 新增位置 6 时，只填物理块 2 的空位；写满后才申请新块并更新页表", 9.2, color=MID)
    c.save("paged_attention.png")


# ---------------------------------------------------------------- 量化：仿射映射
def fig_quant_affine():
    a, b = -1.0, 3.0
    qmin, qmax = -128, 127
    s = (b - a) / (qmax - qmin)
    z = int(max(qmin, min(qmax, qmin - round(a / s))))
    x = 1.0
    q = int(max(qmin, min(qmax, round(x / s) + z)))
    xh = s * (q - z)
    assert (z, q) == (-64, 0)
    assert abs(s - 4 / 255) < 1e-12

    c = Canvas(10.8, 4.9)
    X0, X1 = 1.6, 10.2
    fy, iy, bh = 3.35, 1.55, 0.42
    c.text(0.1, fy + bh / 2, "浮点 x", 11, "bold", BLUE, ha="left")
    c.text(0.1, iy + bh / 2, "整数 q\n（INT8）", 11, "bold", ORANGE, ha="left")
    c.cell(X0, fy, X1 - X0, bh, "", BLUE_BG, BLUE, lw=1.5, name="fbar")
    c.cell(X0, iy, X1 - X0, bh, "", ORANGE_BG, ORANGE, lw=1.5, name="ibar")

    def px(frac):
        return X0 + frac * (X1 - X0)

    pts = [((x_ - a) / (b - a), fl, iq, hi) for x_, fl, iq, hi in [
        (a, "−1（最小值 a）", f"{qmin}", False),
        (0.0, "0", f"{z}（零点 z）", False),
        (x, "1.0（例）", f"{q}", True),
        (b, "3（最大值 b）", f"{qmax}", False)]]
    for k, (fr, fl, iq, hi) in enumerate(pts):
        xx = px(fr)
        col = RED if hi else MID
        c.line(xx, fy, xx, iy + bh, color=col, lw=1.4 if hi else 1.0, ls="--" if not hi else "-")
        c.text(xx, fy + bh + 0.22, fl, 9.5, "bold" if hi else "normal", col)
        c.text(xx, iy - 0.22, iq, 9.5, "bold" if hi else "normal", col)
    mx = px(0.76)
    c.text(mx, 3.05, "线性映射", 10.5, "bold", MID, name="mid0")
    c.text(mx, 2.8, f"s = (b − a) / 255 = {s:.4f}", 10.5, color=MID, name="mid1")
    c.text(mx, 2.55, "量化  q = round(x / s) + z", 10.5, color=MID, name="mid2")
    c.text(mx, 2.3, "反量化  x̂ = s · (q − z)", 10.5, color=MID, name="mid3")
    c.text((X0 + X1) / 2, 0.85, f"例：x = 1.0 → q = {q} → 反量化 x̂ = {xh:.4f}，舍入误差 {abs(xh - x):.4f}", 10.5, "bold", RED)
    c.text((X0 + X1) / 2, 0.4, "浮点 0 被精确映射到整数 z，所以零值反量化后仍是 0", 9.5, color=MID)
    c.save("quant_affine.png")
    print(f"   s={s:.6f} z={z} q={q} x̂={xh:.6f}")


# ---------------------------------------------------------------- 采样：温度 / Top-k / Top-p
def softmax(zs, T=1.0):
    es = [math.exp(v / T) for v in zs]
    t = sum(es)
    return [e / t for e in es]


def fig_sampling():
    logits = [3.0, 2.2, 1.5, 0.8, 0.0, -1.0]
    toks = ["的", "是", "了", "在", "有", "和"]
    p1 = softmax(logits)
    kk = 3
    topk = p1[:kk]
    topk = [v / sum(topk) for v in topk]
    pp, cum, n_p = 0.75, 0.0, 0
    for v in p1:
        cum += v
        n_p += 1
        if cum >= pp:
            break
    topp = [v / sum(p1[:n_p]) for v in p1[:n_p]]
    assert n_p == 2 and abs(sum(p1[:kk]) - 0.903) < 0.001

    c = Canvas(11.6, 6.2)
    pw, ph, gap = 3.6, 2.6, 0.22
    base_h = 1.45

    def panel(col, row, title, vals, kept, sub):
        ox = 0.25 + col * (pw + gap)
        oy = 3.45 - row * (ph + 0.2) + 0.0
        c.box(ox, oy, pw, ph, "#FFFFFF", GRAY, name=f"pn{col}{row}", lw=1.1, radius=0.08)
        c.text(ox + pw / 2, oy + ph - 0.25, title, 10.5, "bold")
        c.text(ox + pw / 2, oy + ph - 0.55, sub, 8.6, color=MID)
        for i, v in enumerate(vals):
            bx = ox + 0.28 + i * 0.52
            h = max(v * base_h, 0.02)
            is_kept = i < kept
            col_ = BLUE if is_kept else GRAY
            c.rect(bx, oy + 0.45, 0.38, h, col_ if (is_kept and v > 0) else (col_), col_, name=f"bar{col}{row}{i}", lw=0.6)
            c.text(bx + 0.19, oy + 0.45 + h + 0.12, f"{v:.2f}", 8.2, color=DARK if is_kept else MID, name=f"v{col}{row}{i}")
            c.text(bx + 0.19, oy + 0.26, toks[i], 9.5, color=DARK if is_kept else MID, name=f"t{col}{row}{i}")

    panel(0, 0, "T = 0.5", softmax(logits, 0.5), 6, "更尖：概率集中在第一名")
    panel(1, 0, "T = 1（原始分布）", p1, 6, "普通 softmax")
    panel(2, 0, "T = 2", softmax(logits, 2.0), 6, "更平：低概率词更容易被抽中")
    panel(0, 1, f"Top-k（k = {kk}）", topk + [0.0] * 3, kk, f"保留前 {kk} 个，覆盖 {sum(p1[:kk]):.0%}，重新归一化")
    panel(1, 1, f"Top-p（p = {pp}）", topp + [0.0] * (6 - n_p), n_p, f"累计达到 {pp} 就停：只留 {n_p} 个（{sum(p1[:n_p]):.1%}）")
    c.text(0.25 + 2 * (pw + gap) + pw / 2, 3.45 - (ph + 0.2) + ph / 2,
           "灰色 = 被截掉的词元\n蓝色 = 保留，数字是\n重新归一化后的概率\n\n温度只改形状，\nTop-k / Top-p 才删候选", 9.5, color=MID)
    c.save("sampling_distribution.png")
    print("   T=1 概率:", [round(v, 3) for v in p1], "累计到前3:", round(sum(p1[:3]), 3))


if __name__ == "__main__":
    fig_kv_cache_steps()
    fig_kv_cache_decode_step()
    fig_continuous_batching()
    fig_paged_attention()
    fig_quant_affine()
    fig_sampling()
