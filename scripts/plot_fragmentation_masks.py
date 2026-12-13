from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ecg_missing.data import load_processed_dataset
from ecg_missing.missing import build_multi_segment_mask

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize fragmented missing masks")
    parser.add_argument("--processed", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ratio", type=float, default=0.4)
    args = parser.parse_args()

    signals, _, _, _ = load_processed_dataset(args.processed, "test")
    signal = np.asarray(signals[0])
    time_axis = (np.arange(len(signal)) - len(signal) / 2) / 360.0
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, sharey=True)
    for ax, segments in zip(axes, [1, 2, 4, 8]):
        mask = build_multi_segment_mask(len(signal), args.ratio, segments)
        ax.plot(time_axis, signal, color="#4c72b0", linewidth=1.0, label="完整信号")
        ax.fill_between(
            time_axis,
            float(signal.min()),
            float(signal.max()),
            where=mask,
            color="#d55e00",
            alpha=0.28,
            label="缺失片段",
        )
        starts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)) == 1)
        stops = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)) == -1)
        ax.set_title(
            f"{segments} 段，共缺失 {mask.mean() * 100:.1f}%（{int(mask.sum())} 个采样点）"
        )
        ax.set_ylabel("幅值")
        ax.legend(loc="upper right", fontsize=9)
        ax.text(
            0.01,
            0.05,
            "缺失区间："
            + ", ".join(f"{a / 360:.3f}–{b / 360:.3f}s" for a, b in zip(starts, stops)),
            transform=ax.transAxes,
            fontsize=8,
        )
    axes[-1].set_xlabel("相对 R 峰时间（秒）")
    fig.suptitle("总缺失时长相同条件下的连续缺失模式", fontsize=18)
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
