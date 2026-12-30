"""Headless architecture diagram generator for DrunkenGPT (`graph.png`)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def write_flow(path: Path | str) -> Path:
    """Render the white-box Transformer + Inference Runtime perturbation pipeline diagram."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Lane headers
    ax.text(
        0.3,
        3.8,
        "Transformer Forward Hooks & Custom Attention",
        fontsize=11,
        fontweight="bold",
        color="#1f4e79",
    )
    ax.text(
        0.3,
        1.85,
        "Inference Runtime (Prefill -> Decode Loop)",
        fontsize=11,
        fontweight="bold",
        color="#6b3e08",
    )

    arch_nodes = (
        (0.3, "Embedding", "Gaussian noise"),
        (2.55, "RoPE", "Phase angle jitter"),
        (4.8, "Self-Attention", "1/x sparse · Sink · Temp"),
        (7.05, "Residual Skip", "Layer bypass"),
        (9.3, "FFN / MLP", "Neuron drop & noise"),
    )
    for idx, (left, title, sub) in enumerate(arch_nodes):
        box = FancyBboxPatch(
            (left, 2.35),
            1.9,
            1.2,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.5,
            edgecolor="#1f4e79",
            facecolor="#e8f1fa",
        )
        ax.add_patch(box)
        ax.text(
            left + 0.95,
            3.12,
            title,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#102a43",
        )
        ax.text(left + 0.95, 2.68, sub, ha="center", va="center", fontsize=8.8, color="#334e68")
        if idx < len(arch_nodes) - 1:
            ax.annotate(
                "",
                xy=(left + 2.25, 2.95),
                xytext=(left + 1.92, 2.95),
                arrowprops={"arrowstyle": "->", "color": "#1f4e79", "lw": 1.5},
            )

    runtime_nodes = (
        (0.3, "Phase Gate", "Prefill / Decode / Both"),
        (3.2, "DrunkenCache (KV)", "FIFO vs Sink · Drift noise"),
        (6.35, "Sampling Pipeline", "Logit noise · RepPen · Top-K/P"),
        (9.3, "StepProbe", "Entropy · Kept · Evicted"),
    )
    for idx, (left, title, sub) in enumerate(runtime_nodes):
        width = 2.65 if idx in (1, 2) else 1.9
        box = FancyBboxPatch(
            (left, 0.35),
            width,
            1.2,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.5,
            edgecolor="#8d5511",
            facecolor="#fdf3e7",
        )
        ax.add_patch(box)
        ax.text(
            left + width / 2,
            1.12,
            title,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#4a2c04",
        )
        ax.text(
            left + width / 2, 0.68, sub, ha="center", va="center", fontsize=8.8, color="#5f3b09"
        )
        if idx < len(runtime_nodes) - 1:
            next_left = runtime_nodes[idx + 1][0]
            ax.annotate(
                "",
                xy=(next_left - 0.03, 0.95),
                xytext=(left + width + 0.03, 0.95),
                arrowprops={"arrowstyle": "->", "color": "#8d5511", "lw": 1.5},
            )

    # Vertical coupling arrows between architecture and runtime
    ax.annotate(
        "",
        xy=(5.75, 1.58),
        xytext=(5.75, 2.32),
        arrowprops={"arrowstyle": "<->", "color": "#52606d", "lw": 1.3, "ls": "--"},
    )
    ax.annotate(
        "",
        xy=(10.25, 1.58),
        xytext=(7.8, 2.32),
        arrowprops={"arrowstyle": "->", "color": "#52606d", "lw": 1.3, "ls": "--"},
    )

    fig.tight_layout()
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    return dest
