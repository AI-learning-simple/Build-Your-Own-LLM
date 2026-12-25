#!/usr/bin/env python3
"""生成 15.2 节从波形到离散 Code 的共享时间轴图。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap

sr = 8000
t = torch.arange(sr // 2) / sr
seg_a = 0.5 * torch.sin(2 * torch.pi * 440 * t)
seg_b = 0.5 * torch.sin(2 * torch.pi * 880 * t)
seg_s = torch.zeros(sr // 5)
audio = torch.cat([seg_a, seg_s, seg_b])
rng = torch.Generator().manual_seed(0)
audio = audio + 0.01 * torch.randn(audio.shape, generator=rng)
frame_len = 160
frames = audio.unfold(0, frame_len, frame_len)


def frame_features(f):
    rms = f.square().mean().sqrt()
    window = torch.hann_window(len(f), periodic=False)
    spec = torch.fft.rfft(f * window).abs()
    freqs = torch.fft.rfftfreq(len(f), d=1 / sr)
    peak_f = freqs[spec.argmax()] if rms > 0.02 else f.new_tensor(0.)
    zcr = (f[1:].signbit() != f[:-1].signbit()).float().mean()
    return torch.stack([rms, peak_f, zcr])


X = torch.stack([frame_features(f) for f in frames])
mu, sd = X.mean(dim=0), X.std(dim=0, unbiased=False)
Xn = (X - mu) / (sd + 1e-9)


def kmeans(Xn, K, iters=50, seed=0):
    rng = torch.Generator().manual_seed(seed)
    centers = Xn[torch.randperm(len(Xn), generator=rng)[:K]]

    def nearest():
        d = (Xn[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
        return d.argmin(dim=1)

    codes = nearest()
    for _ in range(iters):
        for k in range(K):
            members = Xn[codes == k]
            if len(members):
                centers[k] = members.mean(dim=0)
        new_codes = nearest()
        if torch.equal(new_codes, codes):
            break
        codes = new_codes
    return codes, centers


codes, centers = kmeans(Xn, 8)
time = torch.arange(len(audio)) / sr
frame_time = (torch.arange(len(frames)) + 0.5) * frame_len / sr

fig, axes = plt.subplots(5, 1, figsize=(14, 9.5), dpi=170, sharex=True,
                         gridspec_kw={"height_ratios": [2.0, 1.0, 1.0, 1.0, 0.72]}, constrained_layout=True)
regions = [(0.0, 0.5, "440 Hz", "#DDEBF7"), (0.5, 0.7, "silence", "#EEEEEE"), (0.7, 1.2, "880 Hz", "#FCE4D6")]
for axis in axes:
    for left, right, _, color in regions:
        axis.axvspan(left, right, color=color, alpha=0.42, zorder=0)
    axis.axvline(0.5, color="#777777", linestyle="--", linewidth=0.8)
    axis.axvline(0.7, color="#777777", linestyle="--", linewidth=0.8)

axes[0].plot(time, audio, color="#333333", linewidth=0.45)
axes[0].set_ylabel("amplitude")
axes[0].set_title("Waveform: 9600 samples are divided into 60 non-overlapping 20 ms frames", weight="bold")
for tick in range(13):
    axes[0].axvline(tick / 10, color="#999999", linewidth=0.35, alpha=0.35)
for left, right, label, _ in regions:
    axes[0].text((left + right) / 2, 0.93, label, transform=axes[0].get_xaxis_transform(), ha="center", va="top", weight="bold")

axes[1].plot(frame_time, X[:, 0], "-o", markersize=2.8, color="#1F77B4")
axes[1].set_ylabel("RMS")
axes[1].grid(alpha=0.18)
axes[2].step(frame_time, X[:, 1], where="mid", color="#D95F02", linewidth=1.8)
axes[2].set_ylabel("peak Hz")
axes[2].set_yticks([0, 450, 900])
axes[2].grid(alpha=0.18)
axes[3].plot(frame_time, X[:, 2], "-o", markersize=2.8, color="#2E8B57")
axes[3].set_ylabel("zero-crossing rate")
axes[3].grid(alpha=0.18)

cmap = ListedColormap(["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"])
norm = BoundaryNorm([k - 0.5 for k in range(9)], cmap.N)
axes[4].imshow(codes[None, :], aspect="auto", extent=[0, 1.2, 0, 1], cmap=cmap, norm=norm, interpolation="nearest")
axes[4].set_yticks([])
axes[4].set_ylabel("Code ID")
for index, code in enumerate(codes.tolist()):
    if index % 2 == 0:
        axes[4].text((index + 0.5) * 0.02, 0.5, str(code), ha="center", va="center", fontsize=6.5, color="white")
axes[4].set_xlabel("time (seconds)")
axes[4].set_xlim(0, 1.2)

output = Path(__file__).resolve().parent / "audio_tokenization_timeline.png"
fig.savefig(output, bbox_inches="tight")
print(f"saved to {output}")
