# Assignment 3 checkpoints

Checkpoints are **not stored in git** (`*.pt` is ignored). They are published as assets of the GitHub release `a3-m3`
(https://github.com/tapstoptap/deep-learning-261/releases/tag/a3-m3) and can also be reproduced from the commands below.
Every file is a PyTorch dict with `state_dict`, `config`, `seed`, `epoch` (best validation epoch) and `val_vqa_acc`.
For the BERT ablation only the trainable weights are stored (top-2 BERT layers and the fusion model); the rest of
BERT is loaded from `bert-base-uncased`.

## Verify and load
```bash
sha256sum assignment3/checkpoints/*.pt     # compare with the table below
cd assignment3 && python src/evaluate_m3.py --split val     # reloads every checkpoint
```

## Reproduce (from `assignment3/`, data as in `eda/PHASE3_GUIDE.md`)
```bash
python src/extract_features.py     # pooled ResNet-50 and BERT [CLS] features
python src/extract_grid.py         # 7x7x2048 grid features (3.0 GB)
for c in unimodal_a unimodal_b fusion_simple fusion_improved abl_e_nogrid_attn abl_e_ce abl_e_k1000 abl_e_bert_ft2; do
  python src/train.py --config configs/$c.yaml
done
# post-hoc tuned models (configs written by src/tune.py)
for c in fusion_simple_tuned fusion_improved_tuned abl_e_ce_tuned; do python src/train.py --config configs/$c.yaml; done
```
Training is deterministic for a given GPU, driver and library set (`torch.use_deterministic_algorithms(True)`, seeds 261–263); retraining model d with seed 261 gave identical weights in M2. Hashes may differ on other hardware.

## Files
| Model | File | Seed | Best val VQA acc | Size | Commit | sha256 |
|---|---|---|---|---|---|---|
| c: image only | `unimodal_a_s261.pt` | 261 | 25.40 | 11.6 MB | `a0a3a9c` | `89d564e2f41c8f1d726b13f0aa3000fb64eb550e89d5171d8b9fecd1f29f11d0` |
| c: image only | `unimodal_a_s262.pt` | 262 | 25.77 | 11.6 MB | `a0a3a9c` | `e9891498a2595e783cc0bf77da6b3af1ae303a8920a08057b28b0656c198f365` |
| c: image only | `unimodal_a_s263.pt` | 263 | 25.47 | 11.6 MB | `a0a3a9c` | `39bfa15ac130d6074f0ec390696954437fea27080e19f34a99a3a1b54eed27f1` |
| b: text only | `unimodal_b_s261.pt` | 261 | 39.30 | 6.3 MB | `a0a3a9c` | `251f80e5fc24ccc9522083dba2cca0ee7be5f7d2f7c1e7b0b49a67651ef10f70` |
| b: text only | `unimodal_b_s262.pt` | 262 | 39.31 | 6.3 MB | `a0a3a9c` | `d252259e48f1c57fd6a4a923a1a4e370c91fd4fc940514c013fe114bb1dee4ef` |
| b: text only | `unimodal_b_s263.pt` | 263 | 38.95 | 6.3 MB | `a0a3a9c` | `8cb79528a9c06ce13be4e1e2f15ee0929ae883eeeb7734f0b4a66ab9e0a3300e` |
| d: concat fusion | `fusion_simple_s261.pt` | 261 | 44.15 | 14.7 MB | `a0a3a9c` | `10893dcd249b60ee0f68437c025d35e4a0e7a58a7e68af58b421ba0895699dd4` |
| d: concat fusion | `fusion_simple_s262.pt` | 262 | 43.80 | 14.7 MB | `a0a3a9c` | `ee6bb51d9bad8d616cf7eb2ac3810bfee004adc3427573a3be05d8164c3c4344` |
| d: concat fusion | `fusion_simple_s263.pt` | 263 | 43.70 | 14.7 MB | `a0a3a9c` | `31575342ae1c7a9802b79a7c6015752cbb4ff426673af9b5ffd4dfd99017d9fb` |
| e0: product, mean grid | `abl_e_nogrid_attn_s261.pt` | 261 | 42.95 | 18.9 MB | `8d59c22` | `a118c1b1d0966c5bf3f3ce03a083c2acb35186b0bf81d0e430c9bb15a20e8ea0` |
| e0: product, mean grid | `abl_e_nogrid_attn_s262.pt` | 262 | 42.16 | 18.9 MB | `8d59c22` | `cffb9d2eb38b2ccd79cccdc6e65d655edc5b05a57e04ded4fc0afe94e89fb5c1` |
| e0: product, mean grid | `abl_e_nogrid_attn_s263.pt` | 263 | 43.08 | 18.9 MB | `8d59c22` | `6665cc787fb2f14170cdbc8da77bfbec95398640268e62fa5da70fce244d65ce` |
| e: attention fusion | `fusion_improved_s261.pt` | 261 | 42.71 | 30.5 MB | `8d59c22` | `f28d0697f7a0f2304c0a973a881680b7304e7d545d4e6e48ca9c67b860c435d9` |
| e: attention fusion | `fusion_improved_s262.pt` | 262 | 42.83 | 30.5 MB | `8d59c22` | `8c6c8ceee452d5d9f5efa72121e6891521d8bae3c1bf9f704d3d1edef1f86b4b` |
| e: attention fusion | `fusion_improved_s263.pt` | 263 | 42.76 | 30.5 MB | `8d59c22` | `e7cae63726b524159f455f394cac35d16f33eb886875c4d3032bfc5f6928d944` |
| e + hard CE | `abl_e_ce_s261.pt` | 261 | 42.60 | 30.5 MB | `8d59c22` | `74e0bcd697dbb0b3d87d36589da688a4cb00a9dd743211a3e53ed71a80d53517` |
| e + hard CE | `abl_e_ce_s262.pt` | 262 | 43.24 | 30.5 MB | `8d59c22` | `8bc46db2c95c49bb97c05bed21e1612a93444472c38d90859ac61192393becab` |
| e + hard CE | `abl_e_ce_s263.pt` | 263 | 42.07 | 30.5 MB | `8d59c22` | `a7892678b9a207f25aecb10d11413f97dc7a6a49f54f4bdb85eace365d6b538b` |
| e + K = 1000 | `abl_e_k1000_s261.pt` | 261 | 43.11 | 31.4 MB | `8d59c22` | `076e96ced0315a6d8fe372bf36315a491d3ae1f8b545dbd2b870d530cf1c73fc` |
| e + K = 1000 | `abl_e_k1000_s262.pt` | 262 | 42.78 | 31.4 MB | `8d59c22` | `6bb95e5e4a7e0a24ce29029b73a84f7b868e65214d6c0a16cd9a1f399a30fc11` |
| e + K = 1000 | `abl_e_k1000_s263.pt` | 263 | 42.16 | 31.4 MB | `8d59c22` | `4135c3439f012f8e0eaa11666955a1c6d1c8dbd859c3af4fe39f01c0577d5e83` |
| e + BERT top-2 (trainable weights only) | `abl_e_bert_ft2_s261.pt` | 261 | 44.85 | 87.2 MB | `8d59c22` | `6d9abc347b4654e0fc61e971a78f2d5dacf8755e7e8bfd6d3e1baead709ed743` |
| e + BERT top-2 (trainable weights only) | `abl_e_bert_ft2_s262.pt` | 262 | 44.74 | 87.2 MB | `8d59c22` | `e61be58fdcd0931205bb254838573e04f1c843a60643f81fbca197faa3b1dae9` |
| e + BERT top-2 (trainable weights only) | `abl_e_bert_ft2_s263.pt` | 263 | 45.17 | 87.2 MB | `8d59c22` | `10933bee790f59a1240be8d1e8f9702b5ad09c37a53567869bac7455cebe12e0` |
| d tuned (post-hoc, lr 1e-4, dropout 0.5, 40 ep) | `fusion_simple_tuned_s261.pt` | 261 | 44.47 | 14.7 MB | `57e8761`* | `e2a837d8dd72d11c82972baf91ffcac6746023cc7b56850d2c900387e34ab2c1` |
| d tuned (post-hoc, lr 1e-4, dropout 0.5, 40 ep) | `fusion_simple_tuned_s262.pt` | 262 | 44.05 | 14.7 MB | `57e8761`* | `63c39f45275845fd055e7ac36da29f4eda77c0d57df5cce840d8752f786af8ae` |
| d tuned (post-hoc, lr 1e-4, dropout 0.5, 40 ep) | `fusion_simple_tuned_s263.pt` | 263 | 43.94 | 14.7 MB | `57e8761`* | `662fee0b1caca46ea0a49bb51c3af9c7a04b1a4f1a4178b103de46292b2e1a64` |
| e tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `fusion_improved_tuned_s261.pt` | 261 | 43.02 | 30.5 MB | `57e8761`* | `21f647d989a01f6492286e241d5d879bccb013e5694ee31a048600f24373f093` |
| e tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `fusion_improved_tuned_s262.pt` | 262 | 43.24 | 30.5 MB | `57e8761`* | `86b4bd1bbccdd5370e7b81b23a5b80dcc808ba21203b28a27c473d8d35a7a80b` |
| e tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `fusion_improved_tuned_s263.pt` | 263 | 42.22 | 30.5 MB | `57e8761`* | `529673499e1bc1b43e91e8e19b416876890429523c7e9d141c699f59f94aedc5` |
| e + CE tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `abl_e_ce_tuned_s261.pt` | 261 | 43.08 | 30.5 MB | `57e8761`* | `b5fcd8304bdfb55ec467ac221a85f866d3db28fb819aff91b797f3e9c58a9ef0` |
| e + CE tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `abl_e_ce_tuned_s262.pt` | 262 | 42.54 | 30.5 MB | `57e8761`* | `5480c5fe13b2c549e30786ac7e17d1a0b4d9a8d8362fa7b306f256621ba35d9b` |
| e + CE tuned (post-hoc, lr 1e-3, dropout 0.3, 40 ep) | `abl_e_ce_tuned_s263.pt` | 263 | 42.19 | 30.5 MB | `57e8761`* | `a79669fc602168b866ece424e5a1fc29b9c19094c81e1e204452142738cb88fd` |

\* trained with the code of commit `e12a849`/`57e8761` (the post-hoc protocol `report/M3_POSTHOC.md`); training code unchanged from `8d59c22` except that `run_seed` returns its log.
