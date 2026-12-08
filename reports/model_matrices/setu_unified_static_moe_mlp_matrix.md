# Model Evaluation Matrix: SETU Unified Static MoE 36-Class MLP (A–Z + 0–9)

> **Model ID:** `setu_unified_static_moe_mlp`  
> **Task:** Two-Handed Static ISL Fingerspelling & Numerals Mixture-of-Experts (A–Z, 0–9)  
> **Architecture:** UnifiedStaticMoE (26-cls & 10-cls Experts + Joint 36-cls Head + Domain Router)  
> **File:** `models\weights\setu_unified_static_moe_mlp.pth` (2.68 MB)  
> **Last Modified:** 2026-12-02T19:21:43.060881+00:00  
> **Total Parameters:** `695,351` (688,672 weights, 5,067 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.002` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Dropout** | `0.18` | Training specification |
| **Epochs** | `65` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.9450** | Production SLA Passed |
| **Macro F1** | **0.9153** | Production SLA Passed |
| **Realsign Accuracy** | **0.9427** | Production SLA Passed |
| **Static Isl Accuracy** | **0.9173** | Production SLA Passed |
| **Isl Master Accuracy** | **0.9806** | Production SLA Passed |
| **Hf Isl Accuracy** | **0.9820** | Production SLA Passed |
| **Setu Custom Accuracy** | **0.9018** | Production SLA Passed |
| **Isl Numerals Accuracy** | **0.9582** | Production SLA Passed |
| **Macro Precision** | **0.9045** | Production SLA Passed |
| **Macro Recall** | **0.9473** | Production SLA Passed |
| **Latency Cpu Ms** | **4.8950** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `log_temp_alpha` | `parameter` | `[1]` | `float32` | `1` | -0.3272 | 0.0000 | -0.3272 | -0.3272 | 0.3272 | 0.0% |
| `log_temp_num` | `parameter` | `[1]` | `float32` | `1` | -0.7452 | 0.0000 | -0.7452 | -0.7452 | 0.7452 | 0.0% |
| `log_temp_joint` | `parameter` | `[1]` | `float32` | `1` | -0.8027 | 0.0000 | -0.8027 | -0.8027 | 0.8027 | 0.0% |
| `mix_logit` | `parameter` | `[1]` | `float32` | `1` | 2.8391 | 0.0000 | 2.8391 | 2.8391 | 2.8391 | 0.0% |
| `triplet_a` | `parameter` | `[15]` | `int64` | `15` | 6.3333 | 6.6726 | 0.0000 | 18.0000 | 35.0000 | 33.3% |
| `triplet_b` | `parameter` | `[15]` | `int64` | `15` | 10.0000 | 5.9161 | 1.0000 | 19.0000 | 44.6094 | 0.0% |
| `triplet_c` | `parameter` | `[15]` | `int64` | `15` | 11.0000 | 5.9161 | 2.0000 | 20.0000 | 48.0104 | 0.0% |
| `tip_idx` | `parameter` | `[5]` | `int64` | `5` | 12.0000 | 6.3246 | 4.0000 | 20.0000 | 29.6648 | 0.0% |
| `adj_a_idx` | `parameter` | `[4]` | `int64` | `4` | 10.0000 | 5.1640 | 4.0000 | 16.0000 | 21.9089 | 0.0% |
| `adj_b_idx` | `parameter` | `[4]` | `int64` | `4` | 14.0000 | 5.1640 | 8.0000 | 20.0000 | 29.3939 | 0.0% |
| `thumb_target_idx` | `parameter` | `[4]` | `int64` | `4` | 14.0000 | 5.1640 | 8.0000 | 20.0000 | 29.3939 | 0.0% |
| `curl_tip_idx` | `parameter` | `[3]` | `int64` | `3` | 12.0000 | 4.0000 | 8.0000 | 16.0000 | 21.5407 | 0.0% |
| `curl_mcp_idx` | `parameter` | `[3]` | `int64` | `3` | 9.0000 | 4.0000 | 5.0000 | 13.0000 | 16.5831 | 0.0% |
| `alpha_expert.net.0.weight` | `weight` | `[256, 126]` | `float32` | `32,256` | 0.0110 | 0.2052 | -1.3701 | 1.4978 | 36.9053 | 0.0% |
| `alpha_expert.net.0.bias` | `bias` | `[256]` | `float32` | `256` | 0.0065 | 0.0522 | -0.0980 | 0.1109 | 0.8395 | 0.0% |
| `alpha_expert.net.1.weight` | `weight` | `[256]` | `float32` | `256` | 0.8445 | 0.0837 | 0.6070 | 1.0617 | 13.5782 | 0.0% |
| `alpha_expert.net.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.5761 | 0.1341 | -0.9416 | -0.2144 | 9.4632 | 0.0% |
| `alpha_expert.net.1.running_mean` | `running_mean` | `[256]` | `float32` | `256` | -0.5823 | 0.2421 | -2.0167 | -0.1319 | 10.0876 | 0.0% |
| `alpha_expert.net.1.running_var` | `running_var` | `[256]` | `float32` | `256` | 0.4267 | 0.2599 | 0.0969 | 2.2852 | 7.9894 | 0.0% |
| `alpha_expert.net.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 15708.0000 | 0.0000 | 15708.0000 | 15708.0000 | 15708.0000 | 0.0% |
| `alpha_expert.net.4.weight` | `weight` | `[128, 256]` | `float32` | `32,768` | -0.0415 | 0.1911 | -1.2781 | 0.6014 | 35.3917 | 0.0% |
| `alpha_expert.net.4.bias` | `bias` | `[128]` | `float32` | `128` | -0.0042 | 0.0356 | -0.0756 | 0.0724 | 0.4040 | 0.0% |
| `alpha_expert.net.5.weight` | `weight` | `[128]` | `float32` | `128` | 1.6558 | 0.1208 | 1.3392 | 1.9142 | 18.7830 | 0.0% |
| `alpha_expert.net.5.bias` | `bias` | `[128]` | `float32` | `128` | -0.4258 | 0.1765 | -0.7949 | 0.0180 | 5.2116 | 0.0% |
| `alpha_expert.net.5.running_mean` | `running_mean` | `[128]` | `float32` | `128` | -1.2103 | 0.5774 | -2.2527 | 0.5380 | 15.1601 | 0.0% |
| `alpha_expert.net.5.running_var` | `running_var` | `[128]` | `float32` | `128` | 1.7570 | 0.3204 | 1.0798 | 2.8309 | 20.2031 | 0.0% |
| `alpha_expert.net.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 15708.0000 | 0.0000 | 15708.0000 | 15708.0000 | 15708.0000 | 0.0% |
| `alpha_expert.net.7.weight` | `weight` | `[26, 128]` | `float32` | `3,328` | -0.0498 | 0.2933 | -0.9874 | 0.8377 | 17.1627 | 0.0% |
| `alpha_expert.net.7.bias` | `bias` | `[26]` | `float32` | `26` | -0.0076 | 0.1176 | -0.2810 | 0.1304 | 0.5895 | 0.0% |
| `num_expert.net.0.weight` | `weight` | `[256, 126]` | `float32` | `32,256` | 0.0016 | 0.0624 | -0.3559 | 0.3059 | 11.2187 | 0.0% |
| `num_expert.net.0.bias` | `bias` | `[256]` | `float32` | `256` | -0.0026 | 0.0511 | -0.0888 | 0.0947 | 0.8172 | 0.0% |
| `num_expert.net.1.weight` | `weight` | `[256]` | `float32` | `256` | 0.9951 | 0.0484 | 0.8689 | 1.1905 | 15.9403 | 0.0% |
| `num_expert.net.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.0940 | 0.0512 | -0.2509 | 0.0466 | 1.7116 | 0.0% |
| `num_expert.net.1.running_mean` | `running_mean` | `[256]` | `float32` | `256` | -0.0847 | 0.1876 | -0.6340 | 0.5177 | 3.2884 | 0.0% |
| `num_expert.net.1.running_var` | `running_var` | `[256]` | `float32` | `256` | 0.0357 | 0.0467 | 0.0053 | 0.4749 | 0.9393 | 0.0% |
| `num_expert.net.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 212.0000 | 0.0000 | 212.0000 | 212.0000 | 212.0000 | 0.0% |
| `num_expert.net.4.weight` | `weight` | `[128, 256]` | `float32` | `32,768` | -0.0086 | 0.0491 | -0.2262 | 0.1725 | 9.0260 | 0.0% |
| `num_expert.net.4.bias` | `bias` | `[128]` | `float32` | `128` | -0.0028 | 0.0391 | -0.0632 | 0.0592 | 0.4419 | 0.0% |
| `num_expert.net.5.weight` | `weight` | `[128]` | `float32` | `128` | 1.1093 | 0.0340 | 0.9770 | 1.2048 | 12.5558 | 0.0% |
| `num_expert.net.5.bias` | `bias` | `[128]` | `float32` | `128` | 0.0452 | 0.0269 | -0.0472 | 0.1346 | 0.5950 | 0.0% |
| `num_expert.net.5.running_mean` | `running_mean` | `[128]` | `float32` | `128` | -0.7812 | 0.5470 | -2.0631 | 0.9101 | 10.7753 | 0.0% |
| `num_expert.net.5.running_var` | `running_var` | `[128]` | `float32` | `128` | 0.8213 | 0.1995 | 0.3995 | 1.2848 | 9.5603 | 0.0% |
| `num_expert.net.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 212.0000 | 0.0000 | 212.0000 | 212.0000 | 212.0000 | 0.0% |
| `num_expert.net.7.weight` | `weight` | `[10, 128]` | `float32` | `1,280` | -0.0136 | 0.1021 | -0.2443 | 0.1918 | 3.6846 | 0.0% |
| `num_expert.net.7.bias` | `bias` | `[10]` | `float32` | `10` | 0.0253 | 0.0318 | -0.0363 | 0.0587 | 0.1246 | 0.0% |
| `joint_head_36.0.weight` | `weight` | `[384, 198]` | `float32` | `76,032` | -0.0021 | 0.1150 | -1.1339 | 1.0379 | 31.7204 | 0.0% |
| `joint_head_36.0.bias` | `bias` | `[384]` | `float32` | `384` | 0.0083 | 0.0508 | -0.1069 | 0.1292 | 1.0065 | 0.0% |
| `joint_head_36.1.weight` | `weight` | `[384]` | `float32` | `384` | 1.0043 | 0.1483 | 0.4049 | 1.3464 | 19.8926 | 0.0% |
| `joint_head_36.1.bias` | `bias` | `[384]` | `float32` | `384` | -0.2666 | 0.0943 | -0.6491 | -0.0661 | 5.5409 | 0.0% |
| `joint_head_36.4.block.0.weight` | `weight` | `[384, 384]` | `float32` | `147,456` | 0.0041 | 0.0949 | -0.7336 | 0.4307 | 36.4651 | 0.0% |
| `joint_head_36.4.block.0.bias` | `bias` | `[384]` | `float32` | `384` | 0.0217 | 0.0720 | -0.1198 | 0.3377 | 1.4725 | 0.0% |
| `joint_head_36.4.block.1.weight` | `weight` | `[384]` | `float32` | `384` | 0.9747 | 0.2232 | 0.2188 | 1.3404 | 19.5937 | 0.0% |
| `joint_head_36.4.block.1.bias` | `bias` | `[384]` | `float32` | `384` | -0.3834 | 0.0915 | -0.6849 | -0.2082 | 7.7240 | 0.0% |
| `joint_head_36.4.block.4.weight` | `weight` | `[384, 384]` | `float32` | `147,456` | -0.0002 | 0.0848 | -0.6298 | 0.4587 | 32.5687 | 0.0% |
| `joint_head_36.4.block.4.bias` | `bias` | `[384]` | `float32` | `384` | 0.0016 | 0.0364 | -0.0910 | 0.0945 | 0.7132 | 0.0% |
| `joint_head_36.4.block.5.weight` | `weight` | `[384]` | `float32` | `384` | 0.8847 | 0.0662 | 0.6956 | 1.1534 | 17.3847 | 0.0% |
| `joint_head_36.4.block.5.bias` | `bias` | `[384]` | `float32` | `384` | -0.0242 | 0.0388 | -0.1713 | 0.0844 | 0.8948 | 0.0% |
| `joint_head_36.5.weight` | `weight` | `[192, 384]` | `float32` | `73,728` | -0.0006 | 0.0867 | -0.4648 | 0.4756 | 23.5286 | 0.0% |
| `joint_head_36.5.bias` | `bias` | `[192]` | `float32` | `192` | 0.0011 | 0.0612 | -0.1702 | 0.1492 | 0.8466 | 0.0% |
| `joint_head_36.6.weight` | `weight` | `[192]` | `float32` | `192` | 1.2450 | 0.2045 | 0.4128 | 1.5145 | 17.4818 | 0.0% |
| `joint_head_36.6.bias` | `bias` | `[192]` | `float32` | `192` | -0.2482 | 0.0700 | -0.4428 | -0.0889 | 3.5724 | 0.0% |
| `joint_head_36.9.weight` | `weight` | `[36, 192]` | `float32` | `6,912` | -0.0241 | 0.1416 | -0.5499 | 0.5020 | 11.9437 | 0.0% |
| `joint_head_36.9.bias` | `bias` | `[36]` | `float32` | `36` | -0.0086 | 0.0437 | -0.0749 | 0.0752 | 0.2636 | 0.0% |
| `domain_router.0.weight` | `weight` | `[192, 282]` | `float32` | `54,144` | -0.0046 | 0.0808 | -0.6306 | 0.6668 | 18.8294 | 0.0% |
| `domain_router.0.bias` | `bias` | `[192]` | `float32` | `192` | 0.0074 | 0.0377 | -0.0696 | 0.0921 | 0.5313 | 0.0% |
| `domain_router.1.weight` | `weight` | `[192]` | `float32` | `192` | 0.9803 | 0.1471 | 0.3199 | 1.3136 | 13.7351 | 0.0% |
| `domain_router.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.1410 | 0.0858 | -0.4997 | -0.0235 | 2.2859 | 0.0% |
| `domain_router.4.weight` | `weight` | `[96, 192]` | `float32` | `18,432` | 0.0001 | 0.0845 | -0.4741 | 0.4203 | 11.4749 | 0.0% |
| `domain_router.4.bias` | `bias` | `[96]` | `float32` | `96` | 0.0020 | 0.0455 | -0.0894 | 0.0925 | 0.4441 | 0.0% |
| `domain_router.5.weight` | `weight` | `[96]` | `float32` | `96` | 0.9938 | 0.1009 | 0.6644 | 1.2087 | 9.7869 | 0.0% |
| `domain_router.5.bias` | `bias` | `[96]` | `float32` | `96` | -0.0727 | 0.0528 | -0.3015 | 0.0095 | 0.8790 | 0.0% |
| `domain_router.8.weight` | `weight` | `[2, 96]` | `float32` | `192` | -0.0058 | 0.1000 | -0.2867 | 0.2558 | 1.3849 | 0.0% |
| `domain_router.8.bias` | `bias` | `[2]` | `float32` | `2` | 0.0652 | 0.0233 | 0.0487 | 0.0816 | 0.0950 | 0.0% |
| `static_validity_head.0.weight` | `weight` | `[96, 282]` | `float32` | `27,072` | -0.0012 | 0.0961 | -0.9071 | 0.9982 | 15.8180 | 0.0% |
| `static_validity_head.0.bias` | `bias` | `[96]` | `float32` | `96` | 0.0072 | 0.0394 | -0.0596 | 0.0790 | 0.3900 | 0.0% |
| `static_validity_head.1.weight` | `weight` | `[96]` | `float32` | `96` | 1.2770 | 0.1523 | 0.9002 | 1.6354 | 12.5996 | 0.0% |
| `static_validity_head.1.bias` | `bias` | `[96]` | `float32` | `96` | -0.0488 | 0.0521 | -0.1731 | 0.0486 | 0.6977 | 0.0% |
| `static_validity_head.4.weight` | `weight` | `[1, 96]` | `float32` | `96` | -0.0066 | 0.2822 | -0.4854 | 0.5458 | 2.7509 | 0.0% |
| `static_validity_head.4.bias` | `bias` | `[1]` | `float32` | `1` | 0.0109 | 0.0000 | 0.0109 | 0.0109 | 0.0109 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.976876+00:00.</sub>