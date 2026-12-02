"""GPU-resident 7 x 7 ResNet grid features (features/grid.npy) for the attention models."""
import numpy as np
import pandas as pd
import torch

from datasets.vqa import FEATURES

DEV = "cuda"


class Gather:
    """Indexable view store[idx[key]]: grid batches are gathered on the GPU only when requested."""

    def __init__(self, store, idx):
        self.store, self.idx = store, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, key):
        return self.store[self.idx[key]]


def grid_store(source):
    """(fp16 tensor [images, 49, 2048] on the GPU, Series image_id -> row) for one COCO source."""
    index = pd.read_csv(FEATURES / "image_index.csv")
    pos = np.flatnonzero((index.source == source).to_numpy())
    assert pos[-1] - pos[0] + 1 == len(pos), "images of one source must be contiguous"
    arr = np.load(FEATURES / "grid.npy", mmap_mode="r")
    store = torch.empty((len(pos), 49, 2048), dtype=torch.float16, device=DEV)
    for i in range(0, len(pos), 500):
        chunk = np.ascontiguousarray(arr[pos[0] + i: pos[0] + min(i + 500, len(pos))])
        store[i:i + len(chunk)] = torch.from_numpy(chunk).to(DEV)
    return store, pd.Series(np.arange(len(pos)), index=index.image_id.to_numpy()[pos])
