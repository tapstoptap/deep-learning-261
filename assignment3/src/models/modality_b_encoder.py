"""Unimodal B (question only): frozen BERT-base [CLS] feature -> MLP. The image is ignored."""
import torch.nn.functional as F
from torch import nn

from models.head import mlp_head


class TextOnly(nn.Module):
    def __init__(self, n_classes, hidden=1024, dropout=0.5, text_dim=768):
        super().__init__()
        self.head = mlp_head(text_dim, n_classes, hidden, dropout)

    def forward(self, image, text):
        return self.head(F.normalize(text, dim=-1))


class BertFinetuned(nn.Module):
    """Ablation: wraps a fusion model and fine-tunes the top `layers` BERT layers on token ids.

    `text` is the N x 32 tensor of token ids (padding id 0). Layers below the top ones stay frozen
    and in eval mode (no dropout), as in the cached-feature runs.
    """

    def __init__(self, inner, layers=2):
        super().__init__()
        from transformers import AutoModel
        self.inner, self.layers = inner, layers
        self.bert = AutoModel.from_pretrained("bert-base-uncased")
        for p in self.bert.parameters():
            p.requires_grad = False
        for block in self.bert.encoder.layer[-layers:]:
            for p in block.parameters():
                p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        self.bert.eval()
        if mode:
            for block in self.bert.encoder.layer[-self.layers:]:
                block.train()
        return self

    def trainable_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}

    def forward(self, image, ids, **kw):
        cls = self.bert(input_ids=ids, attention_mask=(ids != 0).long()).last_hidden_state[:, 0]
        return self.inner(image, cls, **kw)
