# Draft: Section 5, Analysis and Discussion (2026-11-13)

Draft for the report; figure and table numbers and the "[to be added]" are placeholders. Numbers: LeViT-256 and ResNet-50, ImageNet-C
weather corruptions (snow, frost, fog, brightness), severity 5, batch 64, 10,000 images per corruption unless stated, seed 0.
Check the TENT paper's numbers and all citations against the PDFs before submitting.

**5. Analysis and Discussion**

*TENT's benefit depends on the architecture.* On ResNet-50, TENT behaves as Wang et al. [1] describe. Test-time batch statistics alone
(Norm) raise mean accuracy over the four weather corruptions from 31.1% to 45.2%, and TENT's entropy-minimizing updates add a further
4.2 points (Table 1). On the paper's full stream of 50,000 images per corruption the gain over Norm grows to 8.2 points, and our
per-corruption results fall within about one point of the published ones, which also validates our pipeline. On LeViT-256, by contrast,
almost all of the benefit comes from Norm (50.1% to 54.5%), and TENT's updates do not add to it. TENT scores 47.7%, below both Norm and
no adaptation, and a five-times longer stream does not change this (47.2%). The failure is concentrated in fog, where TENT reaches
26.7% against 54.8% for Norm (Figure 2).

*The failure comes from TENT's updates and is a step-size instability.* Norm uses the same BatchNorm layers and the same batch
statistics as TENT and does well on fog, so the damage must come from TENT's updates to the normalization scale and shift. The first
update on LeViT's fog stream has a gradient of about 12,800, against about 6 on ResNet-50 and about 2 on LeViT's own snow stream. At the
published learning rate (2.5e-4) this first step throws the model off, and it never recovers: prediction entropy rises over the stream
while TENT is trying to lower it. Lowering the learning rate confirms the diagnosis. Fog accuracy is intact at 1e-6 or below (55.2%),
starts to degrade at 3e-6 and fails from 1e-5 upward, so the published rate is roughly 250 times larger than the largest stable value on
LeViT (Figure 3).

*The damage originates in the early and middle layers.* Adapting only the stem, the first stage or the second stage breaks fog (15.1%,
42.4% and 24.7%), while adapting only the last stage or the classification heads leaves it at Norm's level (54.9%). No single layer is
responsible: freezing the layer with the largest first-batch gradient, or the whole first stage, does not prevent the failure. A change
to an early layer propagates through most of the network, which is consistent with these layers being the sensitive ones.

*Stability comes at the cost of the benefit.* At the stable learning rates TENT matches Norm to within 0.1 points on every corruption
(54.6% against 54.5% at 1e-6). The larger rates that help snow and frost (+2.1 and +1.2 points over Norm at 1e-3) destroy fog. No
learning rate we tried gives TENT a net gain over Norm on LeViT, and since TENT costs about 2.8 times the inference time, Norm alone is
the better choice for this model.

*What we did not explain.* We do not know why LeViT's early layers produce such a large fog gradient. Fog shifts early-layer statistics
strongly on ResNet-50 as well, without a spike, so the shift alone is not the cause. One possible factor is that LeViT's BatchNorm layers
sit inside its attention blocks, so changing them may alter the attention pattern abruptly, but we did not test this.

*Limitations.* Results use a single seed, severity 5 and four weather corruptions, and most runs use 10,000 images per corruption. We
cover two BatchNorm models, so we cannot say whether the pattern holds for LayerNorm architectures; ConvNeXt-Tiny and ViT-B results
[to be added] bear on that. Because TENT cannot observe its own accuracy, a deployment on LeViT would show no warning of the failure.

[1] D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. Tent: Fully Test-Time Adaptation by Entropy Minimization. ICLR 2021.
