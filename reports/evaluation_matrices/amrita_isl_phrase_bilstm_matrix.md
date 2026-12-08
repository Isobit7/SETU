# Model Evaluation Matrix: Amrita 53-Class Conv1D+BiLSTM+Attention Phrase Model

> **Model ID:** `amrita_isl_phrase_bilstm`  
> **Task:** Dynamic Continuous ISL Conversational Phrases (53 Classes)  
> **Architecture:** Residual Conv1D + 2-Layer BiLSTM + Attention (316->192->53)  
> **File:** `models\weights\amrita_isl_phrase_bilstm.pth` (8.67 MB)  
> **Last Modified:** 2026-12-03T00:36:54.210047+00:00  
> **Total Parameters:** `2,262,933` (2,223,072 weights, 34,106 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.0014` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Dropout** | `0.35` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.9320** | Production SLA Passed |
| **Val Accuracy** | **0.9536** | Production SLA Passed |
| **Top3 Accuracy** | **0.9806** | Production SLA Passed |
| **Macro F1** | **0.9252** | Production SLA Passed |
| **Top5 Accuracy** | **0.9806** | Production SLA Passed |
| **Macro Precision** | **0.9371** | Production SLA Passed |
| **Macro Recall** | **0.9340** | Production SLA Passed |
| **Latency Cpu Ms** | **11.1750** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pos_emb` | `parameter` | `[1, 32, 160]` | `float32` | `5,120` | 0.0000 | 0.0559 | -0.3010 | 0.3093 | 3.9993 | 0.0% |
| `blend_logit` | `parameter` | `[]` | `float32` | `1` | -0.0921 | 0.0000 | -0.0921 | -0.0921 | 0.0921 | 0.0% |
| `x_mean` | `parameter` | `[316]` | `float32` | `316` | -0.0403 | 0.2948 | -1.0971 | 1.2294 | 5.2812 | 0.6% |
| `x_inv_std` | `parameter` | `[316]` | `float32` | `316` | 127.0036 | 903.4316 | 0.0630 | 10000.0000 | 16192.4824 | 0.0% |
| `spatial_stem.0.weight` | `weight` | `[80, 316]` | `float32` | `25,280` | -0.0003 | 0.0645 | -0.3513 | 0.4430 | 10.2608 | 0.0% |
| `spatial_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0036 | 0.0701 | -0.2579 | 0.1236 | 0.6239 | 0.0% |
| `spatial_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.0731 | 0.0390 | 0.9570 | 1.1375 | 9.6044 | 0.0% |
| `spatial_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0089 | 0.0343 | -0.0870 | 0.0558 | 0.3147 | 0.0% |
| `motion_stem.0.weight` | `weight` | `[80, 458]` | `float32` | `36,640` | 0.0004 | 0.0611 | -0.3977 | 0.4371 | 11.6984 | 0.0% |
| `motion_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0023 | 0.0397 | -0.0797 | 0.0894 | 0.3538 | 0.0% |
| `motion_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.0441 | 0.0434 | 0.9442 | 1.1893 | 9.3464 | 0.0% |
| `motion_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0406 | 0.0247 | -0.0957 | 0.0062 | 0.4247 | 0.0% |
| `tcn1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9966 | 0.0475 | 0.8296 | 1.1245 | 12.6200 | 0.0% |
| `tcn1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0401 | 0.0278 | -0.1488 | 0.0206 | 0.6167 | 0.0% |
| `tcn1.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0005 | 0.0514 | -0.2090 | 0.2357 | 10.0730 | 0.0% |
| `tcn1.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0047 | 0.0281 | -0.0651 | 0.0572 | 0.2532 | 0.0% |
| `tcn1.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | 0.0004 | 0.0468 | -0.2152 | 0.2286 | 11.8409 | 0.0% |
| `tcn1.c5.bias` | `bias` | `[80]` | `float32` | `80` | 0.0048 | 0.0237 | -0.0450 | 0.0500 | 0.2147 | 0.0% |
| `tcn1.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | -0.0003 | 0.0511 | -0.2559 | 0.2503 | 14.1578 | 0.0% |
| `tcn1.d2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0024 | 0.0295 | -0.0593 | 0.0636 | 0.3736 | 0.0% |
| `tcn1.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0000 | 0.0538 | -0.2197 | 0.2138 | 12.1710 | 0.0% |
| `tcn1.proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0054 | 0.0434 | -0.1032 | 0.1018 | 0.5516 | 0.0% |
| `tcn1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9372 | 0.0377 | 0.8384 | 1.0575 | 11.8643 | 0.0% |
| `tcn1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0810 | 0.0276 | -0.1741 | -0.0188 | 1.0816 | 0.0% |
| `tcn1.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | -0.0024 | 0.0727 | -0.3050 | 0.2531 | 5.8205 | 0.0% |
| `tcn1.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | 0.0102 | 0.0744 | -0.1044 | 0.2060 | 0.4688 | 0.0% |
| `tcn1.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | 0.0049 | 0.1149 | -0.4138 | 0.3094 | 9.2025 | 0.0% |
| `tcn1.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0677 | 0.0927 | -0.2947 | 0.1306 | 1.4488 | 0.0% |
| `tcn2.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 1.0040 | 0.0408 | 0.8755 | 1.1177 | 12.7104 | 0.0% |
| `tcn2.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0253 | 0.0296 | -0.0894 | 0.0458 | 0.4915 | 0.0% |
| `tcn2.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0004 | 0.0436 | -0.1752 | 0.2238 | 8.5385 | 0.0% |
| `tcn2.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0027 | 0.0341 | -0.0687 | 0.0628 | 0.3039 | 0.0% |
| `tcn2.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | 0.0011 | 0.0396 | -0.1600 | 0.1956 | 10.0096 | 0.0% |
| `tcn2.c5.bias` | `bias` | `[80]` | `float32` | `80` | -0.0002 | 0.0273 | -0.0797 | 0.0769 | 0.2425 | 0.0% |
| `tcn2.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | 0.0006 | 0.0435 | -0.1887 | 0.1854 | 12.0510 | 0.0% |
| `tcn2.d2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0010 | 0.0317 | -0.0847 | 0.0745 | 0.3997 | 0.0% |
| `tcn2.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0005 | 0.0470 | -0.2013 | 0.2072 | 10.6321 | 0.0% |
| `tcn2.proj.bias` | `bias` | `[160]` | `float32` | `160` | -0.0064 | 0.0370 | -0.0808 | 0.0784 | 0.4739 | 0.0% |
| `tcn2.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9597 | 0.0365 | 0.8843 | 1.1018 | 12.1479 | 0.0% |
| `tcn2.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0577 | 0.0290 | -0.1553 | 0.0174 | 0.8168 | 0.0% |
| `tcn2.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | -0.0019 | 0.0698 | -0.2616 | 0.2771 | 5.5866 | 0.0% |
| `tcn2.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | 0.0053 | 0.0804 | -0.1318 | 0.1851 | 0.5033 | 0.0% |
| `tcn2.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | 0.0050 | 0.1115 | -0.3002 | 0.3039 | 8.9277 | 0.0% |
| `tcn2.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0382 | 0.0949 | -0.2269 | 0.1425 | 1.2908 | 0.0% |
| `gru.weight_ih_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0067 | 0.0835 | -0.3434 | 0.3534 | 23.2115 | 0.0% |
| `gru.weight_hh_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | 0.0001 | 0.0831 | -0.3569 | 0.3759 | 23.0191 | 0.0% |
| `gru.bias_ih_l0` | `bias` | `[480]` | `float32` | `480` | -0.0089 | 0.0640 | -0.1828 | 0.1530 | 1.4144 | 0.0% |
| `gru.bias_hh_l0` | `bias` | `[480]` | `float32` | `480` | -0.0102 | 0.0654 | -0.2024 | 0.1753 | 1.4482 | 0.0% |
| `gru.weight_ih_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0040 | 0.0828 | -0.3624 | 0.3542 | 22.9620 | 0.0% |
| `gru.weight_hh_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | 0.0003 | 0.0817 | -0.3856 | 0.3378 | 22.6433 | 0.0% |
| `gru.bias_ih_l0_reverse` | `bias` | `[480]` | `float32` | `480` | -0.0059 | 0.0665 | -0.1676 | 0.1749 | 1.4610 | 0.0% |
| `gru.bias_hh_l0_reverse` | `bias` | `[480]` | `float32` | `480` | -0.0046 | 0.0687 | -0.1833 | 0.1981 | 1.5077 | 0.0% |
| `gru.weight_ih_l1` | `weight` | `[480, 320]` | `float32` | `153,600` | -0.0004 | 0.0801 | -0.3727 | 0.3742 | 31.4073 | 0.0% |
| `gru.weight_hh_l1` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0015 | 0.0807 | -0.3277 | 0.3431 | 22.3589 | 0.0% |
| `gru.bias_ih_l1` | `bias` | `[480]` | `float32` | `480` | 0.0068 | 0.0770 | -0.1762 | 0.2644 | 1.6926 | 0.0% |
| `gru.bias_hh_l1` | `bias` | `[480]` | `float32` | `480` | 0.0004 | 0.0751 | -0.1935 | 0.2380 | 1.6446 | 0.0% |
| `gru.weight_ih_l1_reverse` | `weight` | `[480, 320]` | `float32` | `153,600` | -0.0003 | 0.0798 | -0.3631 | 0.3712 | 31.2886 | 0.0% |
| `gru.weight_hh_l1_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0011 | 0.0809 | -0.3175 | 0.4066 | 22.4318 | 0.0% |
| `gru.bias_ih_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0074 | 0.0760 | -0.1957 | 0.2592 | 1.6718 | 0.0% |
| `gru.bias_hh_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0055 | 0.0763 | -0.1753 | 0.2723 | 1.6747 | 0.0% |
| `gru_attn.0.weight` | `weight` | `[96, 320]` | `float32` | `30,720` | 0.0003 | 0.0672 | -0.2751 | 0.2744 | 11.7803 | 0.0% |
| `gru_attn.0.bias` | `bias` | `[96]` | `float32` | `96` | -0.0015 | 0.0906 | -0.2345 | 0.1888 | 0.8834 | 0.0% |
| `gru_attn.2.weight` | `weight` | `[2, 96]` | `float32` | `192` | -0.0081 | 0.1337 | -0.2341 | 0.2775 | 1.8511 | 0.0% |
| `gru_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0074 | 0.0723 | -0.2514 | 0.2084 | 7.9180 | 0.0% |
| `gru_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 15.6545 | 0.0000 | 15.6545 | 15.6545 | 15.6545 | 0.0% |
| `gru_head.pre.0.weight` | `weight` | `[224, 1280]` | `float32` | `286,720` | -0.0002 | 0.0445 | -0.2220 | 0.2456 | 23.8250 | 0.0% |
| `gru_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | -0.0005 | 0.0188 | -0.0507 | 0.0453 | 0.2809 | 0.0% |
| `gru_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 1.0050 | 0.0434 | 0.8695 | 1.1177 | 15.0555 | 0.0% |
| `gru_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.0923 | 0.0173 | -0.1392 | -0.0502 | 1.4051 | 0.0% |
| `gru_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | 0.0007 | 0.0513 | -0.1863 | 0.2674 | 5.5943 | 0.0% |
| `gru_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | 0.0026 | 0.0434 | -0.0796 | 0.0745 | 0.3137 | 0.0% |
| `transformer.layers.0.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0001 | 0.0793 | -0.3122 | 0.2835 | 21.9658 | 0.0% |
| `transformer.layers.0.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | -0.0016 | 0.0556 | -0.1913 | 0.2721 | 1.2171 | 0.0% |
| `transformer.layers.0.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | -0.0002 | 0.0681 | -0.2273 | 0.2349 | 10.9005 | 0.0% |
| `transformer.layers.0.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0008 | 0.0346 | -0.1441 | 0.1240 | 0.4366 | 0.0% |
| `transformer.layers.0.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | 0.0008 | 0.0690 | -0.3103 | 0.3821 | 15.6188 | 0.0% |
| `transformer.layers.0.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.0721 | 0.0487 | -0.1775 | 0.0380 | 1.5553 | 0.0% |
| `transformer.layers.0.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0007 | 0.0550 | -0.3366 | 0.2970 | 12.4555 | 0.0% |
| `transformer.layers.0.linear2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0042 | 0.0358 | -0.0833 | 0.0968 | 0.4540 | 0.0% |
| `transformer.layers.0.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9808 | 0.0634 | 0.8037 | 1.1386 | 12.4322 | 0.0% |
| `transformer.layers.0.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0027 | 0.0249 | -0.0612 | 0.0654 | 0.3155 | 0.0% |
| `transformer.layers.0.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9717 | 0.0710 | 0.8211 | 1.2484 | 12.3235 | 0.0% |
| `transformer.layers.0.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0033 | 0.1317 | -0.3878 | 0.3002 | 1.6607 | 0.0% |
| `transformer.layers.1.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0000 | 0.0711 | -0.3014 | 0.2613 | 19.7043 | 0.0% |
| `transformer.layers.1.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | -0.0015 | 0.0422 | -0.1629 | 0.1512 | 0.9232 | 0.0% |
| `transformer.layers.1.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | -0.0001 | 0.0503 | -0.1558 | 0.1612 | 8.0475 | 0.0% |
| `transformer.layers.1.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | -0.0028 | 0.0192 | -0.0597 | 0.0510 | 0.2449 | 0.0% |
| `transformer.layers.1.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | 0.0002 | 0.0657 | -0.2752 | 0.2985 | 14.8770 | 0.0% |
| `transformer.layers.1.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.0911 | 0.0491 | -0.2043 | 0.0188 | 1.8504 | 0.0% |
| `transformer.layers.1.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0008 | 0.0503 | -0.2453 | 0.2054 | 11.3719 | 0.0% |
| `transformer.layers.1.linear2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0054 | 0.0447 | -0.1116 | 0.1091 | 0.5679 | 0.0% |
| `transformer.layers.1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.8693 | 0.0460 | 0.7513 | 0.9965 | 11.0109 | 0.0% |
| `transformer.layers.1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0021 | 0.0400 | -0.1115 | 0.1326 | 0.5050 | 0.0% |
| `transformer.layers.1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9363 | 0.0646 | 0.8200 | 1.2792 | 11.8708 | 0.0% |
| `transformer.layers.1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0022 | 0.1774 | -0.5984 | 0.3925 | 2.2366 | 0.0% |
| `tf_norm.weight` | `weight` | `[160]` | `float32` | `160` | 0.9941 | 0.0504 | 0.8907 | 1.1205 | 12.5904 | 0.0% |
| `tf_norm.bias` | `bias` | `[160]` | `float32` | `160` | -0.0521 | 0.0409 | -0.1536 | 0.0693 | 0.8370 | 0.0% |
| `tf_attn.0.weight` | `weight` | `[64, 160]` | `float32` | `10,240` | -0.0003 | 0.0767 | -0.2766 | 0.2929 | 7.7616 | 0.0% |
| `tf_attn.0.bias` | `bias` | `[64]` | `float32` | `64` | 0.0090 | 0.1093 | -0.2472 | 0.2512 | 0.8702 | 0.0% |
| `tf_attn.2.weight` | `weight` | `[2, 64]` | `float32` | `128` | 0.0124 | 0.1021 | -0.2498 | 0.2352 | 1.1586 | 0.0% |
| `tf_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0115 | 0.0715 | -0.2693 | 0.2077 | 7.8848 | 0.0% |
| `tf_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 15.7904 | 0.0000 | 15.7904 | 15.7904 | 15.7904 | 0.0% |
| `tf_head.pre.0.weight` | `weight` | `[224, 640]` | `float32` | `143,360` | -0.0001 | 0.0473 | -0.1985 | 0.2199 | 17.8963 | 0.0% |
| `tf_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | 0.0035 | 0.0265 | -0.0516 | 0.0644 | 0.3988 | 0.0% |
| `tf_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 1.0098 | 0.0610 | 0.9021 | 1.2014 | 15.1414 | 0.0% |
| `tf_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.1181 | 0.0213 | -0.2262 | -0.0633 | 1.7958 | 0.0% |
| `tf_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | -0.0036 | 0.0536 | -0.2222 | 0.2445 | 5.8475 | 0.0% |
| `tf_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | 0.0083 | 0.0398 | -0.0781 | 0.0682 | 0.2930 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.865177+00:00.</sub>