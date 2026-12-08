"""Matplotlib pictures for the README; all model computations live in tiny_vit.

Run `python vit_visuals.py` to train the model (about a minute) and redraw every picture in images/.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from tiny_vit import (
    CLASSES, DET_CLASSES, FIRST_PATCH, GRID, IMAGE_SIZE, N_DET, N_PATCHES, PATCH_SIZE, TOKENS, Example, ForwardTrace,
    TinyViT, datasets, patchify, predict, train,
)

INK = "#263849"
CLASS_COLORS = ("#ffffff", "#0969da", "#bf3989", "#1a7f37")         # background, square, plus, bar
DET_COLORS = ("#bc4c00", "#8250df")
LOSS_COLORS = {"classification": "#0969da", "segmentation": "#1a7f37", "detection_class": "#bc4c00",
               "detection_box": "#8250df"}
LOSS_LABELS = {"classification": "classification", "segmentation": "segmentation",
               "detection_class": "detection: classes", "detection_box": "detection: boxes"}


def _image(ax: Axes, image: np.ndarray, *, grid: bool = True, title: str = "") -> None:
    ax.imshow(image, cmap="Greys", vmin=0, vmax=1)
    if grid:
        for k in range(1, GRID):
            ax.axhline(k * PATCH_SIZE - 0.5, color="#57606a", lw=1.4)
            ax.axvline(k * PATCH_SIZE - 0.5, color="#57606a", lw=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def _mask(ax: Axes, mask: np.ndarray, *, title: str = "") -> None:
    ax.imshow(mask, cmap=ListedColormap(CLASS_COLORS), vmin=0, vmax=len(CLASS_COLORS) - 1)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def _box(ax: Axes, box: np.ndarray, color: str, label: str = "", dashed: bool = False) -> None:
    cx, cy, w, h = box * IMAGE_SIZE
    ax.add_patch(Rectangle((cx - w / 2 - 0.5, cy - h / 2 - 0.5), w, h, fill=False, edgecolor=color, lw=2.2,
                           ls="--" if dashed else "-"))
    if label:
        ax.text(cx - w / 2 - 0.4, cy - h / 2 - 0.65, label, color=color, fontsize=8, weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})


def _answers(ax: Axes, trace: ForwardTrace, example: Example | None = None, title: str = "") -> None:
    prediction = predict(trace)
    _mask(ax, prediction.mask, title=title)
    if example is not None:
        for box in example.boxes:
            _box(ax, box, "#57606a", dashed=True)
    for d in prediction.detections:
        _box(ax, d.box, DET_COLORS[d.row], f"{TOKENS[1 + d.row]}: {DET_CLASSES[d.label]}")


def _card(ax: Axes, x: float, y: float, w: float, h: float, title: str, detail: str, fill: str) -> None:
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=fill, edgecolor=INK, lw=1.2))
    ax.text(x, y - 0.13, title, ha="center", va="center", color=INK, weight="bold", fontsize=10)
    ax.text(x, y + 0.17, detail, ha="center", va="center", color=INK, fontsize=8.5)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], color: str = INK) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4,
                                                      "shrinkA": 0, "shrinkB": 0})


def architecture_map(model: TinyViT, example: Example) -> None:
    """The whole ViT: image → patches → rows → encoder → three heads, with this image's real answers."""
    trace = model.forward(example.image)
    width = trace.embeddings.shape[1]
    fig = plt.figure(figsize=(11.5, 6.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 11.5), ylim=(6.4, 0))
    ax.set_axis_off()
    ax.text(5.75, 0.3, "A Vision Transformer with three heads: classification, detection and segmentation",
            ha="center", weight="bold", fontsize=12.5, color=INK)
    ax.text(5.75, 0.62, "One forward pass, three answers. The encoder blocks are the GPT block without the mask: "
            "every row may look at every row.", ha="center", fontsize=9.5, color=INK)
    _image(fig.add_axes((0.02, 0.38, 0.14, 0.26)), example.image, title="image (8, 8)")
    _arrow(ax, (1.95, 3.0), (2.35, 3.0))
    x = 3.55
    steps = [(1.25, "Cut into patches", f"16 patches of 2×2 → (16, {PATCH_SIZE * PATCH_SIZE})", "#e9edf1"),
             (2.05, "Patch embedding", f"× W_patch → (16, {width})", "#e9edf1"),
             (2.85, "+ [CLS], [DET1], [DET2]", f"3 learned rows → (19, {width})", "#fff1b8"),
             (3.65, "+ position", f"→ x, (19, {width})", "#e9edf1"),
             (4.55, "Encoder block × 2", "attention (no mask) + feed-forward", "#dcebf8"),
             (5.45, "Normalize, split the rows", "row 0 · rows 1–2 · rows 3–18", "#e9edf1")]
    for y, title, detail, fill in steps:
        _card(ax, x, y, 2.3, 0.56, title, detail, fill)
    for (y0, *_), (y1, *_) in zip(steps, steps[1:]):
        _arrow(ax, (x, y0 + 0.28), (x, y1 - 0.28))
    heads = [(6.15, "[CLS] → class", "× W_class, softmax", "#dcebf8"),
             (8.15, "[DET] rows → objects", "class or no object, + box", "#ffdfb8"),
             (10.15, "patch rows → mask", "× W_seg, pixels back, softmax", "#d6efdf")]
    y_heads, bus = 5.45, 6.05
    ax.plot([x + 1.15, x + 1.45, x + 1.45, heads[-1][0]], [y_heads, y_heads, bus, bus], color=INK, lw=1.2)
    for hx, title, detail, fill in heads:
        _card(ax, hx, y_heads, 1.9, 0.62, title, detail, fill)
        _arrow(ax, (hx, bus), (hx, y_heads + 0.31))
        _arrow(ax, (hx, y_heads - 0.31), (hx, 4.72))
    p = trace.class_probabilities
    bars = fig.add_axes((0.475, 0.3, 0.12, 0.26))
    bars.barh(range(len(CLASSES)), p, color=[CLASS_COLORS[c + 1] for c in range(len(CLASSES))])
    bars.set(yticks=range(len(CLASSES)), yticklabels=CLASSES, xlim=(0, 1), title="class probabilities")
    bars.invert_yaxis()
    bars.tick_params(labelsize=8)
    bars.title.set_fontsize(9)
    _answers(fig.add_axes((0.63, 0.27, 0.15, 0.3)), trace, title="boxes from [DET1], [DET2]")
    _mask(fig.add_axes((0.805, 0.27, 0.15, 0.3)), predict(trace).mask, title="mask from the patch rows")


def patches_map(example: Example) -> None:
    """The image, its patch grid, and the patch table: one row of 4 numbers per patch."""
    patches = patchify(example.image)
    fig = plt.figure(figsize=(10.5, 3.4))
    _image(fig.add_axes((0.01, 0.08, 0.22, 0.78)), example.image, title="1. the image, 8×8 pixels")
    exploded = fig.add_axes((0.27, 0.08, 0.22, 0.78))
    exploded.set(xlim=(-0.5, GRID * 3 - 0.5), ylim=(GRID * 3 - 0.5, -0.5), title="2. cut into 16 patches")
    exploded.title.set_fontsize(10)
    exploded.set_axis_off()
    for p in range(N_PATCHES):
        r, c = divmod(p, GRID)
        exploded.imshow(patches[p].reshape(PATCH_SIZE, PATCH_SIZE), cmap="Greys", vmin=0, vmax=1,
                        extent=(c * 3 - 0.5, c * 3 + 1.5, r * 3 + 1.5, r * 3 - 0.5))
        exploded.add_patch(Rectangle((c * 3 - 0.5, r * 3 - 0.5), 2, 2, fill=False, edgecolor="#57606a", lw=1.2))
        exploded.text(c * 3 + 0.5, r * 3 + 2.15, f"p{p}", ha="center", fontsize=7, color="#57606a")
    table = fig.add_axes((0.6, 0.08, 0.38, 0.78))
    table.imshow(patches, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    table.set(xticks=range(4), xticklabels=["↖", "↗", "↙", "↘"], yticks=range(N_PATCHES),
              yticklabels=[f"p{p}" for p in range(N_PATCHES)], title="3. flatten: the patch table (16, 4)")
    table.title.set_fontsize(10)
    table.tick_params(labelsize=7)
    for (i, j), v in np.ndenumerate(patches):
        table.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else INK)
    fig.text(0.535, 0.47, "→", fontsize=22, ha="center", color=INK)


def attention_map(model: TinyViT, example: Example) -> None:
    """Where [CLS], [DET1] and [DET2] look in the last block, averaged over its heads, drawn on the image."""
    trace = model.forward(example.image)
    fig, axes = plt.subplots(1, FIRST_PATCH + 1, figsize=(11, 3.1), layout="constrained")
    _answers(axes[0], trace, example, title="answers")
    for row, ax in enumerate(axes[1:]):
        weights = np.mean([head.weights[row] for head in trace.blocks[-1].attention.heads], axis=0)
        heat = np.kron(weights[FIRST_PATCH:].reshape(GRID, GRID), np.ones((PATCH_SIZE, PATCH_SIZE)))
        ax.imshow(heat, cmap="Oranges", vmin=0, vmax=heat.max())
        ys, xs = np.nonzero(example.image)
        ax.scatter(xs, ys, s=38, marker="s", color=INK, alpha=0.75)
        for k in range(1, GRID):
            ax.axhline(k * PATCH_SIZE - 0.5, color="#57606a", lw=1)
            ax.axvline(k * PATCH_SIZE - 0.5, color="#57606a", lw=1)
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"where [{TOKENS[row]}] looks (block {len(trace.blocks)})", fontsize=10)


def gallery(model: TinyViT, examples: Sequence[Example], columns: int = 6) -> None:
    """Images and the model's answers: mask colors, boxes; dashed = the right boxes."""
    rows = int(np.ceil(len(examples) / columns))
    fig, axes = plt.subplots(2 * rows, columns, figsize=(1.75 * columns, 3.6 * rows), layout="constrained")
    for k, example in enumerate(examples):
        r, c = divmod(k, columns)
        trace = model.forward(example.image)
        prediction = predict(trace)
        _image(axes[2 * r, c], example.image, grid=False)
        axes[2 * r, c].set_title(f"{CLASSES[prediction.label]} {prediction.probability:.0%}", fontsize=9)
        _answers(axes[2 * r + 1, c], trace, example)
    for ax in axes.flat[2 * len(examples):]:
        ax.set_axis_off()


def training_curves(history: Sequence[dict[str, float]], window: int = 25) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    kernel = np.ones(window) / window
    for key, label in LOSS_LABELS.items():
        values = np.convolve([h[key] for h in history], kernel, mode="valid")
        ax.plot(np.arange(len(values)) + window - 1, values, color=LOSS_COLORS[key], lw=2, label=label)
    ax.set(yscale="log", xlabel="training step", ylabel="loss (log scale)",
           title=f"Training: {len(history):,} steps of 32 images (each curve averaged over {window} steps)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def position_similarity(model: TinyViT) -> None:
    """For every patch, how similar its learned position vector is to every other patch's (cosine)."""
    positions = model.position_embeddings[FIRST_PATCH:]
    unit = positions / np.linalg.norm(positions, axis=1, keepdims=True)
    similarity = unit @ unit.T
    fig, axes = plt.subplots(GRID, GRID, figsize=(5.6, 5.9), layout="constrained")
    for p, ax in enumerate(axes.flat):
        ax.imshow(similarity[p].reshape(GRID, GRID), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.add_patch(Rectangle((p % GRID - 0.5, p // GRID - 0.5), 1, 1, fill=False, edgecolor="#e3a008", lw=2))
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"p{p}", fontsize=8)
    fig.suptitle("Learned position vectors: each patch (yellow) compared with all 16", fontsize=10)


def save_readme_images(folder: str | Path = "images", steps: int = 2500) -> list[Path]:
    """Train the model and redraw every README picture."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    train_set, test_set = datasets()
    model = TinyViT()
    history = train(model, train_set, steps=steps)
    showcase = next(e for e in test_set if CLASSES[e.label] == "plus" and len(e.boxes) == N_DET)
    drawings = {
        "architecture.png": lambda: architecture_map(model, showcase),
        "patches.png": lambda: patches_map(showcase),
        "attention.png": lambda: attention_map(model, showcase),
        "predictions.png": lambda: gallery(model, test_set[:12]),
        "training.png": lambda: training_curves(history),
        "positions.png": lambda: position_similarity(model),
    }
    paths = []
    for name, draw in drawings.items():
        draw()
        path = folder / name
        plt.gcf().savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close("all")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in save_readme_images():
        print(f"Wrote {written}")
