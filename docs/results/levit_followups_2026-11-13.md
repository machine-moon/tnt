# LeViT-256 fog follow-ups (2026-11-13)

TENT, batch 64, 10,000 fog images (severity 5, seed 0), head fix off. Fog accuracy and mean prediction entropy
(`outputs/<run>/metrics.csv`, columns `run,accuracy,entropy`):

| run | what changed | accuracy | entropy |
|---|---|---|---|
| levit_fog_freeze_qkv3 | freeze stages.0.blocks.3.attn.qkv.bn | 0.0865 | 4.757 |
| levit_fog_freeze_stage0 | freeze all of stages.0 | 0.1926 | 4.497 |
| levit_fog_only_stage0 | adapt only stages.0 | 0.4238 | 3.315 |
| levit_fog_only_stem | adapt only the stem | 0.1512 | 5.019 |
| levit_fog_only_stages_1 | adapt only stages.1 | 0.2465 | 5.194 |
| levit_fog_only_stages_2 | adapt only stages.2 | 0.5489 | 2.592 |
| levit_fog_only_heads | adapt only head, head_dist | 0.5485 | 2.589 |
| levit_fog_lr1e-7 | lr 1e-7 | 0.5478 | 2.612 |
| levit_fog_lr1e-6 | lr 1e-6 | 0.5523 | 2.605 |

E8 extension (`plan.py --model levit --only E8 --lrs 1e-7,1e-6,3e-6`), error as printed by the run
(accuracy = 1 - error):

| run | snow | frost | fog | brightness | mean error |
|---|---|---|---|---|---|
| levit_e8_tent_lr1e-07 | 0.5596 | 0.5327 | 0.4522 | 0.2764 | 0.4552 |
| levit_e8_tent_lr1e-06 | 0.5594 | 0.5327 | 0.4477 | 0.2766 | 0.4541 |
| levit_e8_tent_lr3e-06 | 0.5595 | 0.5327 | 0.4983 | 0.2765 | 0.4667 |
