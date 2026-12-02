"""Improved fusion (model e): question-guided attention over the 7 x 7 ResNet grid.

    regions v_i (49 x 2048, L2-normalised), question q (768, L2-normalised)
    a_i   = w . (ReLU(Wv v_i) * ReLU(Wq q))        attention logit of region i
    alpha = softmax_i(a_i);  v = sum_i alpha_i v_i  question-weighted image vector
    joint = ReLU(Wv' v) * ReLU(Wq' q)               element-wise product fusion
    logits = MLP head(joint)

`attention=False` gives the control e0: the same product fusion on the plain mean of the
grid, so attention is the only difference between e and e0.
"""
import torch.nn.functional as F
from torch import nn

from models.head import mlp_head


class AttentionFusion(nn.Module):
    def __init__(self, n_classes, hidden=1024, dropout=0.5, image_dim=2048, text_dim=768,
                 joint=1024, attention=True):
        super().__init__()
        self.attention = attention
        if attention:
            self.v_att, self.q_att = nn.Linear(image_dim, joint), nn.Linear(text_dim, joint)
            self.score = nn.Linear(joint, 1)
        self.v_out, self.q_out = nn.Linear(image_dim, joint), nn.Linear(text_dim, joint)
        self.head = mlp_head(joint, n_classes, hidden, dropout)

    def forward(self, grid, text, return_attention=False):
        v = F.normalize(grid.float(), dim=-1)  # B x 49 x 2048
        q = F.normalize(text.float(), dim=-1)  # B x 768
        alpha = None
        if self.attention:
            logit = self.score(F.relu(self.v_att(v)) * F.relu(self.q_att(q)).unsqueeze(1)).squeeze(-1)
            alpha = logit.float().softmax(dim=1)  # B x 49
            pooled = (alpha.unsqueeze(-1) * v).sum(1)
        else:
            pooled = v.mean(1)
        logits = self.head(F.relu(self.v_out(pooled)) * F.relu(self.q_out(q)))
        return (logits, alpha) if return_attention else logits


class ProductFusion(AttentionFusion):
    """Control e0: product fusion on the mean of the grid, no attention."""

    def __init__(self, n_classes, hidden=1024, dropout=0.5, **kw):
        super().__init__(n_classes, hidden, dropout, attention=False, **kw)
