from fusion.attention_fusion import AttentionFusion, ProductFusion
from fusion.early_fusion import ConcatFusion
from models.modality_a_encoder import ImageOnly
from models.modality_b_encoder import BertFinetuned, TextOnly

MODELS = {"image_only": ImageOnly, "text_only": TextOnly, "concat_fusion": ConcatFusion,
          "attention_fusion": AttentionFusion, "product_fusion": ProductFusion}


def build_model(cfg, n_classes):
    model = MODELS[cfg["model"]](n_classes, cfg["hidden"], cfg["dropout"])
    if cfg.get("finetune_bert_layers", 0):
        model = BertFinetuned(model, cfg["finetune_bert_layers"])
    return model


def checkpoint_state(model):
    """Full state dict, or only the trainable weights when BERT layers are fine-tuned."""
    return model.trainable_state() if isinstance(model, BertFinetuned) else model.state_dict()


def load_checkpoint_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=not isinstance(model, BertFinetuned))
    assert not unexpected and all(k.startswith("bert.") for k in missing)
