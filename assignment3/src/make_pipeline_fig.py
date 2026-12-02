"""Pipeline diagram for the M3 report and slides (no photos). Usage: python src/make_pipeline_fig.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from datasets.vqa import A3  # noqa: E402

BOXES = {
    "raw": (0.1, 3.0, "Raw paired data\nCOCO image +\nquestion (VQA v2)"),
    "pre": (2.4, 3.0, "Preprocessing\nresize 256, crop 224;\nBERT tokens (max 32)"),
    "enc": (4.7, 3.0, "Frozen encoders\nResNet-50 grid 7×7×2048\nBERT [CLS] 768"),
    "dl": (7.0, 3.0, "Data loader\ncached fp16 features,\nbatches of 256"),
    "fus": (2.4, 0.9, "Fusion\nd: concatenation\ne: question-guided attention"),
    "head": (4.7, 0.9, "MLP head\nLayerNorm, 1024, ReLU,\ndropout 0.5, 771 classes"),
    "loss": (7.0, 0.9, "Loss + optimisation\nsoft-score BCE,\nAdamW, 20 epochs"),
    "pred": (9.3, 0.9, "Prediction +\nevaluation\nargmax, VQA accuracy"),
}


def main():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11.6), ax.set_ylim(0, 4.6), ax.axis("off")
    for key, (x, y, text) in BOXES.items():
        ax.add_patch(FancyBboxPatch((x, y), 2.15, 1.2, boxstyle="round,pad=0.04", fc="#e8eef7", ec="#3b5b8c", lw=1.2))
        ax.text(x + 1.075, y + 0.6, text, ha="center", va="center", fontsize=8.2)

    def arrow(a, b, rad=0.0):
        (x1, y1, _), (x2, y2, _) = BOXES[a], BOXES[b]
        if y1 == y2:
            p1, p2 = (x1 + 2.19, y1 + 0.6), (x2 - 0.04, y2 + 0.6)
        else:  # dl (top right) -> fus (bottom left)
            p1, p2 = (x1 + 1.0, y1 - 0.04), (x2 + 1.0, y2 + 1.24)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, color="#3b5b8c",
                                     connectionstyle=f"arc3,rad={rad}"))

    for a, b in (("raw", "pre"), ("pre", "enc"), ("enc", "dl"), ("fus", "head"), ("head", "loss"), ("loss", "pred")):
        arrow(a, b)
    ax.add_patch(FancyArrowPatch((8.0, 2.96), (3.5, 2.14), arrowstyle="-|>", mutation_scale=14, color="#3b5b8c",
                                 connectionstyle="arc3,rad=0.0"))
    ax.text(6.9, 2.3, "image and question features", fontsize=8, ha="center", color="#3b5b8c")
    ax.text(0.2, 0.35, "Each ablation changes one box: loss (BCE → CE), vocabulary (K = 771 → 1000), BERT (top 2 layers trained),\n"
            "fusion (concat / attention / product), or removes one modality at test time.", fontsize=8.3, va="center", color="#444", linespacing=1.5)
    fig.tight_layout()
    out = A3 / "results" / "figures"
    fig.savefig(out / "pipeline.png", dpi=170)
    fig.savefig(out / "pipeline.pdf")


if __name__ == "__main__":
    main()
