"""Cache the frozen ResNet-50 layer4 grid (7 x 7 x 2048, fp16) for every image, for model e.

Same weights, transform and image order as extract_features.py (image_index.csv).
Reads images only; no answers are loaded.
Usage: python src/extract_grid.py
"""
import time

import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50

from datasets.vqa import FEATURES, SOURCE, split_ids
from extract_features import DEV, Images


def main():
    ids = {s: split_ids(s) for s in SOURCE}
    items = [(SOURCE[s], int(i)) for s in SOURCE for i in sorted(ids[s].image_id.unique())]
    index = pd.read_csv(FEATURES / "image_index.csv")
    assert [tuple(r) for r in index.itertuples(index=False, name=None)] == items, "image order differs from image_index.csv"

    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    body = torch.nn.Sequential(*list(net.children())[:-2]).eval().to(DEV)  # up to layer4
    dl = torch.utils.data.DataLoader(Images(items), batch_size=32, num_workers=4)
    out = np.lib.format.open_memmap(FEATURES / "grid.npy", mode="w+", dtype=np.float16,
                                    shape=(len(items), 49, 2048))
    t0, pos = time.time(), 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for batch in dl:
            g = body(batch.to(DEV))  # B x 2048 x 7 x 7
            g = g.flatten(2).transpose(1, 2).half().cpu().numpy()
            out[pos:pos + len(g)] = g
            pos += len(g)
    out.flush()
    print(f"grid features {out.shape} in {time.time() - t0:.0f} s")

    # check: spatial mean of the grid equals the cached pooled feature
    pooled = np.load(FEATURES / "image.npy")
    rng = np.random.default_rng(261)
    pick = np.sort(rng.choice(len(items), 500, replace=False))
    m = out[pick].astype(np.float32).mean(1)
    p = pooled[pick].astype(np.float32)
    cos = (m * p).sum(1) / (np.linalg.norm(m, axis=1) * np.linalg.norm(p, axis=1))
    print(f"cosine(mean grid, pooled) over 500 images: min {cos.min():.5f}, mean {cos.mean():.5f}")
    assert cos.min() > 0.99 and np.isfinite(m).all()


if __name__ == "__main__":
    main()
