#!/usr/bin/env python3
"""第 11 章后半（推理服务系统）配图：推理并行（TP/PP/EP）、Chunked Prefill 时间线、
Prefill/Decode 分离、投机解码的接受与修正分布。

图中的数字全部在脚本里由公式算出，并与正文对照断言。
时间线里的数字是示意用的玩具数字，不是实测。
"""
from figlib import *


# ---------------------------------------------------------------- 推理并行 TP / PP / EP
def fig_inference_parallel():
    c = Canvas(12.0, 4.5)
    W, H, Y0 = 3.8, 4.2, 0.15
    xs = [0.15 + i * 3.95 for i in range(3)]
    for x in xs:
        c.box(x, Y0, W, H, "#FFFFFF", GRAY, lw=1.4, radius=0.12)

    # ---- TP
    x = xs[0]
    c.text(x + W / 2, Y0 + H - 0.35, "张量并行 TP：每层切开", 11.5, "bold")
    c.text(x + W / 2, Y0 + H - 0.8, "同一层的权重按列切成 4 段", 9, color=MID)
    cw = 0.7
    for i in range(4):
        c.cell(x + 0.5 + i * (cw + 0.04), 1.95, cw, 1.35, f"第 {i + 1} 段", SHARD[i], SHARD[i],
               tc="white", size=9, weight="bold")
        c.text(x + 0.5 + i * (cw + 0.04) + cw / 2, 1.7, f"卡 {i}", 9, color=MID)
    c.arrow((x + W / 2, 1.1), (x + W / 2, 1.5), color=MID)
    c.cell(x + 0.5, 0.78, W - 1.0, 0.32, "每层结束：all-reduce 合并", GRAY_BG, GRAY, tc=MID, size=9)
    c.text(x + W / 2, 0.4, "代价：每层都通信，依赖高速互联", 9, color=RED, weight="bold")

    # ---- PP
    x = xs[1]
    c.text(x + W / 2, Y0 + H - 0.35, "流水线并行 PP：按层切开", 11.5, "bold")
    c.text(x + W / 2, Y0 + H - 0.8, "每张卡持有连续几层，请求依次经过", 9, color=MID)
    for i, (nm, rng) in enumerate([("卡 A", "层 1–10"), ("卡 B", "层 11–20"), ("卡 C", "层 21–30"), ("卡 D", "层 31–40")]):
        yy = 2.8 - i * 0.66
        c.cell(x + 0.9, yy, 1.5, 0.48, f"{nm}：{rng}", SHARD[i], SHARD[i], tc="white", size=9, weight="bold")
        if i < 3:
            c.arrow((x + 1.65, yy - 0.18), (x + 1.65, yy), color=MID)
    c.text(x + 3.15, 2.45, "激活\n向下传", 8.5, color=MID)
    c.text(x + W / 2, 0.4, "代价：首尾段易成瓶颈，KV 分段存放", 9, color=RED, weight="bold")

    # ---- EP
    x = xs[2]
    c.text(x + W / 2, Y0 + H - 0.35, "专家并行 EP：切 MoE 专家", 11.5, "bold")
    c.text(x + W / 2, Y0 + H - 0.8, "每个词元只发往被选中的专家", 9, color=MID)
    ex = [x + 0.25 + i * 0.86 for i in range(4)]
    ew = 0.78
    toks = [("词元 a", ORANGE, 0), ("词元 b", GREEN, 2), ("词元 c", PURPLE, 2)]
    for k, (nm, col, tgt) in enumerate(toks):
        tx = x + 0.45 + k * 1.05
        c.cell(tx, 2.95, 0.9, 0.36, nm, col, col, tc="white", size=8.5, weight="bold")
        c.arrow((ex[tgt] + ew / 2 + (k - 1) * 0.0 + (0.15 if k == 2 else 0), 2.35), (tx + 0.45, 2.93), color=col, lw=1.6)
    for i in range(4):
        hot = i == 2
        c.cell(ex[i], 1.65, ew, 0.7, f"专家\n{i * 2}–{i * 2 + 1}", RED_BG if hot else GRAY_BG, RED if hot else GRAY,
               tc=DARK, size=8.5, lw=1.8 if hot else 1.0)
        c.text(ex[i] + ew / 2, 1.42, f"卡 {i}", 8.5, color=MID)
    c.text(ex[2] + ew / 2, 1.1, "最忙：决定整批延迟", 8.5, color=RED, weight="bold")
    c.text(x + W / 2, 0.75, "all-to-all：按路由结果跨卡发送", 8.5, color=MID)
    c.text(x + W / 2, 0.4, "代价：路由通信，专家负载不均衡", 9, color=RED, weight="bold")
    c.save("inference_parallel.png")


# ---------------------------------------------------------------- Chunked Prefill 时间线
def fig_chunked_prefill():
    CHUNK, DEC, NCH = 1.0, 0.5, 4          # 一个块 1 个时间单位，一步解码 0.5，提示切成 4 块
    PREFILL = CHUNK * NCH
    # 不分块：整段预填充 4，随后连续解码
    gap_no = PREFILL + DEC
    # 分块：每个迭代 = 1 块 + 1 步解码
    it = CHUNK + DEC
    gap_ck = it
    ttft_no, ttft_ck = PREFILL, it * NCH
    assert (gap_no, gap_ck, ttft_no, ttft_ck) == (4.5, 1.5, 4.0, 6.0)

    u = 0.95
    X0 = 1.75
    c = Canvas(10.4, 5.0)

    def tx(t):
        return X0 + t * u

    def rowlabels(yP, yD):
        c.text(X0 - 0.12, yP + 0.25, "长提示 P", 9.5, ha="right")
        c.text(X0 - 0.12, yD + 0.25, "解码请求 D", 9.5, ha="right")

    # ---- 上：不分块
    c.text(X0, 4.72, "不分块：整个提示一次预填充", 11, "bold", ha="left")
    yP, yD = 3.95, 3.3
    rowlabels(yP, yD)
    c.cell(tx(0), yP, PREFILL * u, 0.5, "整段预填充（4）", ORANGE, ORANGE, tc="white", size=9.5, weight="bold")
    c.cell(tx(0), yD, PREFILL * u, 0.5, "D 被迫等待", GRAY_BG, GRAY, tc=MID, size=9, ls="--")
    for k in range(4):
        c.cell(tx(PREFILL + k * DEC), yD, DEC * u, 0.5, "d", BLUE, BLUE, tc="white", size=9, weight="bold")
    c.arrow((tx(0), 3.08), (tx(gap_no), 3.08), color=RED, lw=1.4, style="<|-|>")
    c.text(tx(gap_no / 2), 2.9, f"D 相邻两个词元的间隔 {gap_no:g}", 9.5, color=RED, weight="bold")
    c.text(tx(4) + 0.15, 4.2, f"预填充完成于 {ttft_no:g}", 9.5, ha="left")

    # ---- 下：分块
    c.text(X0, 2.4, "分块：每个迭代 1 块提示 + 1 步解码", 11, "bold", ha="left")
    yP, yD = 1.65, 1.0
    rowlabels(yP, yD)
    for k in range(NCH):
        t0 = k * it
        c.cell(tx(t0), yP, CHUNK * u, 0.5, f"块 {k + 1}", ORANGE, ORANGE, tc="white", size=9.5, weight="bold")
        c.cell(tx(t0), yD, CHUNK * u, 0.5, "", GRAY_BG, GRAY, ls="--", lw=0.8)
        c.cell(tx(t0 + CHUNK), yD, DEC * u, 0.5, "d", BLUE, BLUE, tc="white", size=9, weight="bold")
    c.arrow((tx(CHUNK + DEC - it), 0.78), (tx(gap_ck), 0.78), color=GREEN, lw=1.4, style="<|-|>")
    c.text(tx(gap_ck / 2) + 0.3, 0.6, f"D 相邻两个词元的间隔 {gap_ck:g}", 9.5, color=GREEN, weight="bold")
    c.text(tx(5.5) + 0.15, 1.9, f"预填充完成于 {ttft_ck:g}（第 4 个迭代结束）", 9.5, ha="left")
    c.text(X0, 0.2, "横向是时间（任意单位，玩具数字，非实测）；d = 一步解码；设 D 在 0 时刻刚吐出一个词元", 8.8, color=MID, ha="left")
    c.save("chunked_prefill.png")


# ---------------------------------------------------------------- Prefill / Decode 分离
def fig_pd_disaggregation():
    c = Canvas(11.6, 3.9)
    # 请求
    c.cell(0.2, 1.6, 1.3, 1.0, "新请求\n（提示）", GRAY_BG, GRAY, size=10)
    c.arrow((2.0, 2.1), (1.5, 2.1), color=MID)
    # Prefill 池
    c.box(2.0, 0.85, 3.1, 2.5, BLUE_BG, BLUE, lw=1.6, radius=0.12, name="pool_p")
    c.text(3.55, 3.05, "Prefill 池", 11.5, "bold", BLUE)
    c.text(3.55, 2.72, "计算密集：一次处理整段提示", 8.8, color=MID)
    for i in range(2):
        c.cell(2.3, 1.95 - i * 0.55, 2.5, 0.45, f"Prefill worker {i + 1}", "#FFFFFF", BLUE, size=9)
    c.text(3.55, 1.05, "产物：提示的 KV Cache", 8.8, color=BLUE, weight="bold")
    # KV 传输
    c.arrow((6.35, 2.1), (5.1, 2.1), color=RED, lw=2.0)
    c.text(5.72, 2.45, "传 KV", 9.5, color=RED, weight="bold")
    c.text(5.72, 1.75, "带宽、延迟", 8.5, color=RED)
    # Decode 池
    c.box(6.35, 0.85, 3.1, 2.5, GREEN_BG, GREEN, lw=1.6, radius=0.12, name="pool_d")
    c.text(7.9, 3.05, "Decode 池", 11.5, "bold", GREEN)
    c.text(7.9, 2.72, "访存密集：逐词元生成", 8.8, color=MID)
    for i in range(3):
        c.cell(6.65, 2.05 - i * 0.4, 2.5, 0.34, f"Decode worker {i + 1}", "#FFFFFF", GREEN, size=9)
    c.text(7.9, 1.05, "持续自回归，流式输出", 8.8, color=GREEN, weight="bold")
    c.arrow((10.2, 2.1), (9.45, 2.1), color=MID)
    c.cell(10.2, 1.6, 1.2, 1.0, "返回\n词元", GRAY_BG, GRAY, size=10)
    c.text(3.55, 0.5, "按提示长度、到达率扩缩", 9, color=MID)
    c.text(7.9, 0.5, "按并发数、KV 容量扩缩", 9, color=MID)
    c.save("pd_disaggregation.png")
    # 箭头方向：新请求 → Prefill → Decode → 返回；上面第一条箭头 xy/xytext 已按 (终点, 起点) 写


# ---------------------------------------------------------------- 投机解码
def fig_speculative():
    p = (0.6, 0.4)
    q = (0.9, 0.1)
    acc = tuple(min(a, b) for a, b in zip(p, q))          # 被接受的概率质量
    rej = 1 - sum(acc)
    resid = tuple(max(a - b, 0) for a, b in zip(p, q))
    r = tuple(v / sum(resid) for v in resid)
    final = tuple(a + rej * b for a, b in zip(acc, r))
    assert [round(v, 6) for v in acc] == [0.6, 0.1] and round(rej, 6) == 0.3
    assert [round(v, 6) for v in r] == [0.0, 1.0]
    assert [round(v, 6) for v in final] == [0.6, 0.4]

    c = Canvas(13.6, 4.9)
    # ---- 左：一轮
    c.text(3.0, 4.6, "一轮投机（k = 4）", 11.5, "bold")
    cw, ch = 0.95, 0.5
    gx = 0.08
    X = 1.45
    rows = [("草稿 q 提出", 3.7), ("目标 p 验证", 2.75), ("本轮输出", 1.8)]
    for nm, y in rows:
        c.text(X - 0.12, y + ch / 2, nm, 9.5, ha="right")
    for i in range(4):
        x = X + i * (cw + gx)
        c.cell(x, 3.7, cw, ch, f"x{i + 1}", BLUE_BG, BLUE, tc=DARK, size=10)
    ver = [("接受", GREEN, "white"), ("接受", GREEN, "white"), ("拒绝", RED, "white"), ("丢弃", GRAY_BG, MID)]
    for i, (lab, fc, tc) in enumerate(ver):
        x = X + i * (cw + gx)
        c.cell(x, 2.75, cw, ch, lab, fc, fc if fc != GRAY_BG else GRAY, tc=tc, size=10, weight="bold",
               ls="--" if lab == "丢弃" else "-")
        c.arrow((x + cw / 2, 3.27), (x + cw / 2, 3.68), color=MID, lw=1.1)
    for i in range(2):
        x = X + i * (cw + gx)
        c.cell(x, 1.8, cw, ch, f"x{i + 1}", GREEN, GREEN, tc="white", size=10, weight="bold")
    c.cell(X + 2 * (cw + gx), 1.8, cw, ch, "补采 1 个", PURPLE, PURPLE, tc="white", size=9.5, weight="bold")
    c.arrow((X + 2 * (cw + gx) + cw / 2, 2.73), (X + 2 * (cw + gx) + cw / 2, 2.32), color=PURPLE, lw=1.4)
    c.text(3.0, 1.2, "补采来自修正分布 r，不是原来的 p", 9.5, color=PURPLE, weight="bold")
    c.text(3.0, 0.8, "连续接受 2 个，加补采 1 个：本轮前进 3 个词元", 9.5, color=MID)
    c.text(3.0, 0.45, "若 4 个全接受，再从 p 多采 1 个：最多前进 k+1 = 5 个", 9.5, color=MID)

    # ---- 右：两个词元的修正分布例子
    c.text(9.9, 4.6, "为什么补采要用修正分布：p = (0.6, 0.4)，q = (0.9, 0.1)", 10.5, "bold")
    bw = 0.34
    scale = 1.7
    base = 1.7
    charts = [("目标 p", p, BLUE), ("草稿 q", q, ORANGE), ("接受的质量\nmin(p, q)", acc, GREEN), ("修正分布 r\n= norm(max(p−q, 0))", r, PURPLE),
              ("最终分布", final, BLUE)]
    cx0 = 6.9
    step = 1.3
    for k, (nm, vals, col) in enumerate(charts):
        x = cx0 + k * step
        for i, v in enumerate(vals):
            bx = x + i * (bw + 0.1)
            if v > 0:
                c.rect(bx, base, bw, v * scale, col, col, name=f"bar{k}{i}")
            c.text(bx + bw / 2, base + v * scale + 0.15, f"{v:.1f}", 9, color=DARK)
            c.text(bx + bw / 2, base - 0.18, "AB"[i], 9, color=MID)
        c.text(x + bw + 0.05, base + scale + 0.55, nm, 8.2, color=MID)
    c.text(cx0 + 3 * step - 0.26, base + 0.5, "+ 0.3 ×", 8.5, color=GRAY)
    c.text(cx0 + 4 * step - 0.26, base + 0.5, "=", 12, color=GRAY)
    c.text(9.9, 0.95, f"拒绝概率 = 1 − 0.6 − 0.1 = {rej:.1f}；拒绝后全部补到 B（r = (0, 1)）", 9.2, color=MID)
    c.text(9.9, 0.55, "最终 = 接受的质量 (0.6, 0.1) + 0.3 × r (0, 1) = (0.6, 0.4) = p", 9.2, color=GREEN, weight="bold")
    c.save("speculative_decoding.png")


if __name__ == "__main__":
    fig_inference_parallel()
    fig_chunked_prefill()
    fig_pd_disaggregation()
    fig_speculative()
