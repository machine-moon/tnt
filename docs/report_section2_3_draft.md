# Draft: Sections 2 and 3 of the report (2026-11-18)

Draft text for the Method and Implementation sections, in author-year citation style. Items in square brackets still need to be filled in or confirmed. Before submitting, check the author lists, page numbers and venues of every reference against the papers, confirm the GPU name on the VM, and check whether the authors' TENT code uses Nesterov momentum.

**2. Method**

This work studies fully test-time adaptation, in which a model trained on a source distribution must adapt to a shifted target distribution using only unlabeled test inputs, without access to the source data or to ground-truth labels (Wang et al., 2021). Test data arrives as a stream of batches. For each batch, the model must first produce its predictions, after which it may update its parameters before the next batch arrives.

The method under study is Test Entropy Minimization (TENT), proposed by Wang et al. (2021), which we evaluate as published and without modification. TENT is built on two principal ideas. The first is that prediction confidence can serve as a substitute for supervision. Wang et al. (2021) observe that, under distribution shift, predictions with greater uncertainty are more likely to be incorrect. TENT therefore quantifies the uncertainty of each prediction by the Shannon entropy (Shannon, 1948) of the model's output distribution,

$$H(\hat{y}) = -\sum_{c=1}^{C} p(\hat{y}_c)\,\log p(\hat{y}_c),$$

and minimizes the mean entropy over each test batch. This objective requires no labels. For the 1,000 ImageNet classes, entropy ranges from 0 for a fully confident prediction to ln 1000 ≈ 6.91 nats for a uniform prediction.

The second idea is that adaptation is restricted to the normalization layers. All convolutional, attention and linear weights remain fixed. Within each normalization layer, the feature statistics stored during training are replaced by statistics estimated from the current test batch, an approach previously shown to improve robustness to corruptions on its own (Schneider et al., 2020; Nado et al., 2020). In addition, only the channel-wise scale γ and shift β of batch normalization (Ioffe & Szegedy, 2015) are optimized:

$$\hat{z} = \gamma \,\frac{z - \mu_t}{\sqrt{\sigma_t^2 + \epsilon}} + \beta,$$

where μ_t and σ_t² denote the mean and variance of the features z over the current test batch. According to Wang et al. (2021), these affine parameters constitute less than 1% of the model's parameters. Consequently, the adaptation remains inexpensive, and the extent to which the model can depart from its pretrained behaviour is limited.

Adaptation proceeds online. For each incoming batch, TENT performs a forward pass using test-batch statistics and outputs the resulting predictions. It then computes the mean prediction entropy as the loss, backpropagates it to γ and β alone, and applies a single optimizer step. The updated parameters are retained for subsequent batches. Because predictions are produced before the update, the model is never evaluated on a batch on which it has already adapted. For ImageNet, Wang et al. (2021) optimize with stochastic gradient descent with momentum, using a learning rate of 0.00025 at a batch size of 64. We adopt these published settings.

**References**

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (pp. 448–456).

Nado, Z., Padhy, S., Sculley, D., D'Amour, A., Lakshminarayanan, B., & Snoek, J. (2020). Evaluating prediction-time batch normalization for robustness under covariate shift. *arXiv preprint arXiv:2006.10963*.

Schneider, S., Rusak, E., Eck, L., Bringmann, O., Brendel, W., & Bethge, M. (2020). Improving robustness against common corruptions by covariate shift adaptation. In *Advances in Neural Information Processing Systems 33 (NeurIPS)*.

Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal, 27*(3), 379–423.

Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). Tent: Fully test-time adaptation by entropy minimization. In *International Conference on Learning Representations (ICLR)*.

**3. Implementation and Data**

**3.1 Implementation**

The experimental pipeline was implemented in PyTorch (Paszke et al., 2019) as a configurable experiment runner. Each run is defined by a YAML configuration file that specifies the model, the corruptions and severities, the adaptation method and its hyperparameters, and the random seed. Every run records its resolved configuration, its per-corruption metrics and its per-image predictions. Consequently, all tables and figures in this report are produced by analysis scripts from saved results, without any model being rerun.

*TENT.* Our implementation follows the description of Wang et al. (2021) and the authors' public code (Wang, 2021). At initialization, every normalization layer is placed in training mode, so that it normalizes its inputs with the statistics of the current test batch, and its stored running statistics are removed. All parameters are frozen except the channel-wise scale γ and shift β of the normalization layers. For each batch, the model performs a single forward pass, records its predictions, computes the mean prediction entropy, backpropagates this loss, and takes one optimizer step. Predictions are therefore always recorded before the update on the same batch, and the updated parameters are carried over to the next batch, as in the non-episodic setting of the original work.

Our implementation departs from the authors' code in two respects. First, the authors' code adapts only two-dimensional batch normalization layers. Applied without modification, it would adapt only 4 of the 64 batch normalization layers in LeViT-256 and none of the layers in ViT-B/16, which employs layer normalization exclusively. We therefore adapt every type of normalization layer, including one- and two-dimensional batch normalization and layer normalization, in accordance with the paper's description of adapting all normalization layers. Second, the authors' code places the entire model in training mode, whereas our implementation does so only for the normalization layers. Since the models studied here apply no dropout during adaptation, this difference does not affect the computation.

*Norm baseline.* The Norm baseline uses the same test-batch normalization statistics as TENT but performs no gradient updates. It corresponds to prediction-time batch normalization (Nado et al., 2020) and to the method of Schneider et al. (2020) without any weighting toward the training statistics. It is also the "BN" baseline reported by Wang et al. (2021). For models without batch normalization, such as ViT-B/16, there are no batch statistics to replace, and Norm is therefore identical to no adaptation.

*Measurement.* In addition to accuracy, each run records, for every image, the predicted class, the prediction entropy, the confidence of the top-ranked class, and the cross-entropy loss with respect to the true label. The loss is used only for analysis and is never available to TENT. During TENT runs, the norm of each gradient update is logged through optimizer hooks, which leave the TENT update itself unchanged. A separate profiling command measures the time per batch, divided into the forward pass, the loss computation, the backward pass and the optimizer step, together with throughput and memory consumption.

*Verification.* The implementation was verified in two ways. On a small test model, the outputs of Norm and TENT match normalization computed by hand from each batch's own mean and variance. On the full benchmark, ResNet-50 adapted with TENT over the complete 50,000-image stream reproduces the per-corruption error rates reported by Wang et al. (2021) to within approximately one percentage point, and the Norm baseline matches the paper's BN baseline to within 0.6 percentage points.

**3.2 Models**

We study four architectures, all pretrained on ImageNet (Deng et al., 2009) and loaded through the timm library (Wightman, 2019) with pinned checkpoints, so that every member of the team uses identical weights.

- **ResNet-50** (He et al., 2016), checkpoint `resnet50.tv_in1k`, which provides the original torchvision weights. ResNet-50 is the architecture on which TENT was developed and evaluated, and it therefore serves as our reference model. It contains 25.6 million parameters, of which TENT adapts 53,120 (0.21%).
- **LeViT-256** (Graham et al., 2021), checkpoint `levit_256.fb_dist_in1k`, a hybrid architecture that combines convolution and attention and employs batch normalization throughout, including within its attention blocks. It contains 18.9 million parameters, of which TENT adapts 73,152 (0.39%).
- **ViT-B/16** (Dosovitskiy et al., 2021), checkpoint `vit_base_patch16_224.orig_in21k_ft_in1k`, a pure transformer that employs only layer normalization. It contains 86.6 million parameters, of which TENT adapts 38,400 (0.044%).
- **ConvNeXt-Large** (Liu et al., 2022), checkpoint `convnext_large.fb_in22k_ft_in1k`, a modern convolutional network that employs only layer normalization, evaluated at its native resolution of 224 × 224. It contains 197.8 million parameters. [Adapted parameter count to be added from our runs.]

These models allow TENT to be compared on the convolutional network for which it was designed and on three more recent architectures that differ in their structure (convolutional, hybrid and transformer) and in the manner in which they normalize their features.

**3.3 Data**

All experiments use ImageNet-C (Hendrycks & Dietterich, 2019), which applies 15 types of corruption, each at five levels of severity, to the 50,000 images of the ImageNet validation set. We restrict the study to the four weather corruptions (snow, frost, fog and brightness), which correspond to our focus on low-visibility conditions, and use the highest severity, level 5, for all adaptation experiments. ImageNet-C images are provided at a resolution of 224 × 224 pixels. Accordingly, no resizing or cropping is applied, and the images are only normalized with the standard ImageNet channel means and standard deviations.

For each corruption, we evaluate the first 10,000 images of a fixed random permutation of the 50,000 available images (seed 0), which yields approximately ten images per class. Every method and model is therefore evaluated on the same images, presented in the same order, so that differences between them cannot be attributed to the data. ResNet-50 and LeViT-256 are additionally evaluated on the full stream of 50,000 images, the length used by Wang et al. (2021), both to compare our results with the paper and to determine whether a longer stream changes them. For the analysis of entropy and loss prior to adaptation, the unadapted models are evaluated at all five severity levels. A smaller subset of 2,048 images is used for a preliminary correctness check of the pipeline.

**3.4 Implementation Choices**

In addition to the adaptation of all normalization layer types (Section 3.1) and the shared 10,000-image evaluation stream (Section 3.3), several further implementation choices have a direct bearing on the results reported in this study.

We adopt the published ImageNet configuration of Wang et al. (2021): stochastic gradient descent with a learning rate of 0.00025 at a batch size of 64, a single update per batch, and no weight decay. Since the paper does not specify the momentum coefficient, a value of 0.9 is used. All evaluation is performed online, as in the original work. Each batch is therefore scored before the model adapts to it, and no separate set of images is reserved for adaptation. The model and the optimizer are restored to their pretrained state at the beginning of each corruption, so that adaptation to one corruption cannot influence the results obtained on another. In the batch-size experiments, the learning rate is scaled linearly with the batch size (0.00025 × batch size / 64), so that the magnitude of the update per image remains comparable across batch sizes. A single exception to the published procedure concerns LeViT-256 at a batch size of one. In this setting, the two batch normalization layers that follow global pooling receive only one value per channel, and batch statistics therefore cannot be computed. In these runs alone, the two layers retain their training statistics and are excluded from adaptation.

All reported results are obtained with a single random seed (seed 0), and the main comparison was repeated with two further seeds in order to estimate the variation between runs. Deterministic GPU kernels are used throughout, so that repeating a run on the same machine yields identical results. ResNet-50 and LeViT-256 were evaluated in 32-bit floating-point precision on an NVIDIA RTX 3060 Ti, whereas ViT-B/16 and ConvNeXt-Large use 16-bit (bfloat16) mixed precision to fit in memory. [Update the hardware details once the ViT-B/16 reruns and the ConvNeXt-Large runs on the VM are complete.] The first ViT-B/16 results were obtained on an Apple M5. A re-evaluation of the unadapted ViT-B/16 on our GPU reproduced their accuracy to within 0.02 percentage points on each corruption, which confirms that results from the two machines are comparable. All timing results are measured on our GPU. Finally, for the cost measurements, each profile discards 10 warm-up batches and reports the average over 50 timed batches. The single exception is ResNet-50 with TENT at a batch size of 64, for which 5 warm-up and 10 timed batches were used, because preloading the default number of batches exceeded the memory of the GPU. We report activation memory rather than peak memory, because the latter includes input batches that are preloaded by the profiler.

**References (Section 3)**

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255).

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations*.

Graham, B., El-Nouby, A., Touvron, H., Stock, P., Joulin, A., Jégou, H., & Douze, M. (2021). LeViT: A vision transformer in ConvNet's clothing for faster inference. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 12259–12269).

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778).

Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. In *International Conference on Learning Representations*.

Nado, Z., Padhy, S., Sculley, D., D'Amour, A., Lakshminarayanan, B., & Snoek, J. (2020). Evaluating prediction-time batch normalization for robustness under covariate shift. *arXiv preprint arXiv:2006.10963*.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*.

Schneider, S., Rusak, E., Eck, L., Bringmann, O., Brendel, W., & Bethge, M. (2020). Improving robustness against common corruptions by covariate shift adaptation. In *Advances in Neural Information Processing Systems 33*.

Wang, D. (2021). *tent* [Computer software]. GitHub. https://github.com/DequanWang/tent

Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). Tent: Fully test-time adaptation by entropy minimization. In *International Conference on Learning Representations*.

Wightman, R. (2019). *PyTorch image models* [Computer software]. GitHub. https://github.com/huggingface/pytorch-image-models

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 11976–11986).

