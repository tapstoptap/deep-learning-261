"""Train one model configuration on cached features, for each seed. Uses train and val only.

Usage: python src/train.py --config configs/unimodal_a.yaml
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from datasets.grid import Gather, grid_store  # noqa: E402
from datasets.vqa import A3, hard_labels, load_features, load_rows, load_vocab, soft_targets  # noqa: E402
from models import build_model, checkpoint_state  # noqa: E402

DEV = "cuda"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def token_ids(rows):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    enc = tok(list(rows.question), padding="max_length", truncation=True, max_length=32, return_tensors="pt")
    return enc["input_ids"].to(DEV)


def tensors(rows, vocab, cfg=None, grid=None):
    """[image, text, soft targets] aligned to `rows`.

    Default (cfg None): pooled ResNet and cached BERT [CLS] features, as in M2. With
    features: grid, `image` is a Gather view of the 7 x 7 grid `grid = (store, lookup)`;
    with finetune_bert_layers > 0, `text` is the token-id matrix instead of [CLS] features.
    """
    cfg = cfg or {}
    image, text = load_features(rows)
    soft = torch.from_numpy(soft_targets(rows, vocab)).to(DEV)
    image, text = torch.from_numpy(image).to(DEV), torch.from_numpy(text).to(DEV)
    if cfg.get("features", "pooled") == "grid":
        store, lookup = grid
        image = Gather(store, torch.from_numpy(lookup.loc[rows.image_id].to_numpy()).to(DEV))
    if cfg.get("finetune_bert_layers", 0):
        text = token_ids(rows)
    return [image, text, soft]


@torch.no_grad()
def predict(model, image, text, batch=1024):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([model(image[i:i + batch], text[i:i + batch]).argmax(1)
                          for i in range(0, len(image), batch)])


def run_seed(cfg, seed, train, val, n_classes, hard=None, save=True):
    set_seed(seed)
    model = build_model(cfg, n_classes).to(DEV)
    bert = [p for n, p in model.named_parameters() if n.startswith("bert.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
    groups = [{"params": rest}] + ([{"params": bert, "lr": cfg["bert_lr"]}] if bert else [])
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    hard_ce = cfg.get("loss", "soft_score_bce") == "hard_ce"
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    gen = torch.Generator().manual_seed(seed)
    image, text, target = train
    n, bs = len(image), cfg["batch_size"]
    ckpt = A3 / "checkpoints" / f"{cfg['name']}_s{seed}.pt"
    history, best = [], None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        torch.cuda.synchronize()
        t0, total = time.perf_counter(), 0.0
        order = torch.randperm(n, generator=gen).to(DEV)
        for i in range(0, n, bs):
            j = order[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(image[j], text[j])
            # per-sample loss, averaged over the batch: BCE summed over answers (soft targets),
            # or cross-entropy on the majority answer (hard_ce; answers outside the vocabulary ignored)
            if hard_ce:
                loss = F.cross_entropy(logits.float(), hard[j], ignore_index=-100, reduction="sum") / len(j)
            else:
                loss = loss_fn(logits.float(), target[j]) / len(j)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        pred = predict(model, val[0], val[1])
        val_acc = 100 * val[2][torch.arange(len(pred), device=DEV), pred].mean().item()
        history.append({"epoch": epoch, "train_loss": total / n, "val_vqa_acc": val_acc, "seconds": seconds})
        if best is None or val_acc > best["val_vqa_acc"]:
            best = history[-1]
            if save:
                torch.save({"state_dict": checkpoint_state(model), "config": cfg, "seed": seed,
                            "epoch": epoch, "val_vqa_acc": val_acc}, ckpt)
    log = {"config": cfg, "seed": seed, "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "params_total": sum(p.numel() for p in model.parameters()),
           "best_epoch": best["epoch"], "best_val_vqa_acc": best["val_vqa_acc"],
           "mean_epoch_seconds": float(np.mean([h["seconds"] for h in history[1:]])),
           "train_seconds_total": sum(h["seconds"] for h in history), "history": history}
    if save:
        (A3 / "results" / "logs" / f"{cfg['name']}_s{seed}.json").write_text(json.dumps(log, indent=1))
    print(f"{cfg['name']} seed {seed}: best val VQA acc {best['val_vqa_acc']:.2f}% at epoch {best['epoch']}")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, first seed, 2,000 train questions, nothing saved")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    (A3 / "checkpoints").mkdir(exist_ok=True)
    (A3 / "results" / "logs").mkdir(parents=True, exist_ok=True)
    vocab = load_vocab(cfg.get("k", 771))
    data = load_rows(["train", "val"])
    if args.smoke:
        cfg = {**cfg, "epochs": 1, "seeds": cfg["seeds"][:1]}
        data = {"train": data["train"].iloc[:2000].reset_index(drop=True),
                "val": data["val"].iloc[:1000].reset_index(drop=True)}
    grid = grid_store("train2014") if cfg.get("features") == "grid" else None
    train, val = tensors(data["train"], vocab, cfg, grid), tensors(data["val"], vocab, cfg, grid)
    hard = None
    if cfg.get("loss") == "hard_ce":
        hard = torch.from_numpy(hard_labels(data["train"], vocab)).to(DEV)
        print(f"hard_ce: {100 * float((hard < 0).float().mean()):.2f}% of train questions have a majority "
              f"answer outside K={len(vocab)} and are ignored")
    for seed in cfg["seeds"]:
        run_seed(cfg, seed, train, val, len(vocab), hard, save=not args.smoke)


if __name__ == "__main__":
    main()
