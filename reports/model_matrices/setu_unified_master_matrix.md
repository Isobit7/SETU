# Model Evaluation Matrix: SETU Consolidated Unified Master Model (Static 36 + Dynamic 287)

> **Model ID:** `setu_unified_master`  
> **Task:** Unified Continuous ISL Recognition (A-Z + 0-9 + 287 Dynamic Signs)  
> **Architecture:** UnifiedMasterModule (MoE 36 MLP + Conv1D-BiLSTM 53 + INCLUDE LSTM 263)  
> **File:** `models\weights\setu_unified_master.pth` (39.01 MB)  
> **Last Modified:** 2026-12-09T07:23:28.220131+00:00  
> **Total Parameters:** `10,203,859` (10,136,576 weights, 59,916 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Merge Mode** | `lossless_state_dict_duplication` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Static Test Accuracy** | **0.9585** | Production SLA Passed |
| **Static Macro F1** | **0.9335** | Production SLA Passed |
| **Amrita Test Accuracy** | **0.8835** | Production SLA Passed |
| **Latency Cpu Ms** | **7.8820** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `static_moe.log_temp_alpha` | `parameter` | `[1]` | `float32` | `1` | -0.3272 | 0.0000 | -0.3272 | -0.3272 | 0.3272 | 0.0% |
| `static_moe.log_temp_num` | `parameter` | `[1]` | `float32` | `1` | -0.7452 | 0.0000 | -0.7452 | -0.7452 | 0.7452 | 0.0% |
| `static_moe.log_temp_joint` | `parameter` | `[1]` | `float32` | `1` | -0.8027 | 0.0000 | -0.8027 | -0.8027 | 0.8027 | 0.0% |
| `static_moe.mix_logit` | `parameter` | `[1]` | `float32` | `1` | 2.8391 | 0.0000 | 2.8391 | 2.8391 | 2.8391 | 0.0% |
| `static_moe.triplet_a` | `parameter` | `[15]` | `int64` | `15` | 6.3333 | 6.6726 | 0.0000 | 18.0000 | 35.0000 | 33.3% |
| `static_moe.triplet_b` | `parameter` | `[15]` | `int64` | `15` | 10.0000 | 5.9161 | 1.0000 | 19.0000 | 44.6094 | 0.0% |
| `static_moe.triplet_c` | `parameter` | `[15]` | `int64` | `15` | 11.0000 | 5.9161 | 2.0000 | 20.0000 | 48.0104 | 0.0% |
| `static_moe.tip_idx` | `parameter` | `[5]` | `int64` | `5` | 12.0000 | 6.3246 | 4.0000 | 20.0000 | 29.6648 | 0.0% |
| `static_moe.adj_a_idx` | `parameter` | `[4]` | `int64` | `4` | 10.0000 | 5.1640 | 4.0000 | 16.0000 | 21.9089 | 0.0% |
| `static_moe.adj_b_idx` | `parameter` | `[4]` | `int64` | `4` | 14.0000 | 5.1640 | 8.0000 | 20.0000 | 29.3939 | 0.0% |
| `static_moe.thumb_target_idx` | `parameter` | `[4]` | `int64` | `4` | 14.0000 | 5.1640 | 8.0000 | 20.0000 | 29.3939 | 0.0% |
| `static_moe.curl_tip_idx` | `parameter` | `[3]` | `int64` | `3` | 12.0000 | 4.0000 | 8.0000 | 16.0000 | 21.5407 | 0.0% |
| `static_moe.curl_mcp_idx` | `parameter` | `[3]` | `int64` | `3` | 9.0000 | 4.0000 | 5.0000 | 13.0000 | 16.5831 | 0.0% |
| `static_moe.alpha_expert.net.0.weight` | `weight` | `[256, 126]` | `float32` | `32,256` | 0.0110 | 0.2052 | -1.3701 | 1.4978 | 36.9053 | 0.0% |
| `static_moe.alpha_expert.net.0.bias` | `bias` | `[256]` | `float32` | `256` | 0.0065 | 0.0522 | -0.0980 | 0.1109 | 0.8395 | 0.0% |
| `static_moe.alpha_expert.net.1.weight` | `weight` | `[256]` | `float32` | `256` | 0.8445 | 0.0837 | 0.6070 | 1.0617 | 13.5782 | 0.0% |
| `static_moe.alpha_expert.net.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.5761 | 0.1341 | -0.9416 | -0.2144 | 9.4632 | 0.0% |
| `static_moe.alpha_expert.net.1.running_mean` | `running_mean` | `[256]` | `float32` | `256` | -0.5823 | 0.2421 | -2.0167 | -0.1319 | 10.0876 | 0.0% |
| `static_moe.alpha_expert.net.1.running_var` | `running_var` | `[256]` | `float32` | `256` | 0.4267 | 0.2599 | 0.0969 | 2.2852 | 7.9894 | 0.0% |
| `static_moe.alpha_expert.net.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 15708.0000 | 0.0000 | 15708.0000 | 15708.0000 | 15708.0000 | 0.0% |
| `static_moe.alpha_expert.net.4.weight` | `weight` | `[128, 256]` | `float32` | `32,768` | -0.0415 | 0.1911 | -1.2781 | 0.6014 | 35.3917 | 0.0% |
| `static_moe.alpha_expert.net.4.bias` | `bias` | `[128]` | `float32` | `128` | -0.0042 | 0.0356 | -0.0756 | 0.0724 | 0.4040 | 0.0% |
| `static_moe.alpha_expert.net.5.weight` | `weight` | `[128]` | `float32` | `128` | 1.6558 | 0.1208 | 1.3392 | 1.9142 | 18.7830 | 0.0% |
| `static_moe.alpha_expert.net.5.bias` | `bias` | `[128]` | `float32` | `128` | -0.4258 | 0.1765 | -0.7949 | 0.0180 | 5.2116 | 0.0% |
| `static_moe.alpha_expert.net.5.running_mean` | `running_mean` | `[128]` | `float32` | `128` | -1.2103 | 0.5774 | -2.2527 | 0.5380 | 15.1601 | 0.0% |
| `static_moe.alpha_expert.net.5.running_var` | `running_var` | `[128]` | `float32` | `128` | 1.7570 | 0.3204 | 1.0798 | 2.8309 | 20.2031 | 0.0% |
| `static_moe.alpha_expert.net.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 15708.0000 | 0.0000 | 15708.0000 | 15708.0000 | 15708.0000 | 0.0% |
| `static_moe.alpha_expert.net.7.weight` | `weight` | `[26, 128]` | `float32` | `3,328` | -0.0498 | 0.2933 | -0.9874 | 0.8377 | 17.1627 | 0.0% |
| `static_moe.alpha_expert.net.7.bias` | `bias` | `[26]` | `float32` | `26` | -0.0076 | 0.1176 | -0.2810 | 0.1304 | 0.5895 | 0.0% |
| `static_moe.num_expert.net.0.weight` | `weight` | `[256, 126]` | `float32` | `32,256` | 0.0016 | 0.0624 | -0.3559 | 0.3059 | 11.2187 | 0.0% |
| `static_moe.num_expert.net.0.bias` | `bias` | `[256]` | `float32` | `256` | -0.0026 | 0.0511 | -0.0888 | 0.0947 | 0.8172 | 0.0% |
| `static_moe.num_expert.net.1.weight` | `weight` | `[256]` | `float32` | `256` | 0.9951 | 0.0484 | 0.8689 | 1.1905 | 15.9403 | 0.0% |
| `static_moe.num_expert.net.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.0940 | 0.0512 | -0.2509 | 0.0466 | 1.7116 | 0.0% |
| `static_moe.num_expert.net.1.running_mean` | `running_mean` | `[256]` | `float32` | `256` | -0.0847 | 0.1876 | -0.6340 | 0.5177 | 3.2884 | 0.0% |
| `static_moe.num_expert.net.1.running_var` | `running_var` | `[256]` | `float32` | `256` | 0.0357 | 0.0467 | 0.0053 | 0.4749 | 0.9393 | 0.0% |
| `static_moe.num_expert.net.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 212.0000 | 0.0000 | 212.0000 | 212.0000 | 212.0000 | 0.0% |
| `static_moe.num_expert.net.4.weight` | `weight` | `[128, 256]` | `float32` | `32,768` | -0.0086 | 0.0491 | -0.2262 | 0.1725 | 9.0260 | 0.0% |
| `static_moe.num_expert.net.4.bias` | `bias` | `[128]` | `float32` | `128` | -0.0028 | 0.0391 | -0.0632 | 0.0592 | 0.4419 | 0.0% |
| `static_moe.num_expert.net.5.weight` | `weight` | `[128]` | `float32` | `128` | 1.1093 | 0.0340 | 0.9770 | 1.2048 | 12.5558 | 0.0% |
| `static_moe.num_expert.net.5.bias` | `bias` | `[128]` | `float32` | `128` | 0.0452 | 0.0269 | -0.0472 | 0.1346 | 0.5950 | 0.0% |
| `static_moe.num_expert.net.5.running_mean` | `running_mean` | `[128]` | `float32` | `128` | -0.7812 | 0.5470 | -2.0631 | 0.9101 | 10.7753 | 0.0% |
| `static_moe.num_expert.net.5.running_var` | `running_var` | `[128]` | `float32` | `128` | 0.8213 | 0.1995 | 0.3995 | 1.2848 | 9.5603 | 0.0% |
| `static_moe.num_expert.net.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 212.0000 | 0.0000 | 212.0000 | 212.0000 | 212.0000 | 0.0% |
| `static_moe.num_expert.net.7.weight` | `weight` | `[10, 128]` | `float32` | `1,280` | -0.0136 | 0.1021 | -0.2443 | 0.1918 | 3.6846 | 0.0% |
| `static_moe.num_expert.net.7.bias` | `bias` | `[10]` | `float32` | `10` | 0.0253 | 0.0318 | -0.0363 | 0.0587 | 0.1246 | 0.0% |
| `static_moe.joint_head_36.0.weight` | `weight` | `[384, 198]` | `float32` | `76,032` | -0.0021 | 0.1150 | -1.1339 | 1.0379 | 31.7204 | 0.0% |
| `static_moe.joint_head_36.0.bias` | `bias` | `[384]` | `float32` | `384` | 0.0083 | 0.0508 | -0.1069 | 0.1292 | 1.0065 | 0.0% |
| `static_moe.joint_head_36.1.weight` | `weight` | `[384]` | `float32` | `384` | 1.0043 | 0.1483 | 0.4049 | 1.3464 | 19.8926 | 0.0% |
| `static_moe.joint_head_36.1.bias` | `bias` | `[384]` | `float32` | `384` | -0.2666 | 0.0943 | -0.6491 | -0.0661 | 5.5409 | 0.0% |
| `static_moe.joint_head_36.4.block.0.weight` | `weight` | `[384, 384]` | `float32` | `147,456` | 0.0041 | 0.0949 | -0.7336 | 0.4307 | 36.4651 | 0.0% |
| `static_moe.joint_head_36.4.block.0.bias` | `bias` | `[384]` | `float32` | `384` | 0.0217 | 0.0720 | -0.1198 | 0.3377 | 1.4725 | 0.0% |
| `static_moe.joint_head_36.4.block.1.weight` | `weight` | `[384]` | `float32` | `384` | 0.9747 | 0.2232 | 0.2188 | 1.3404 | 19.5937 | 0.0% |
| `static_moe.joint_head_36.4.block.1.bias` | `bias` | `[384]` | `float32` | `384` | -0.3834 | 0.0915 | -0.6849 | -0.2082 | 7.7240 | 0.0% |
| `static_moe.joint_head_36.4.block.4.weight` | `weight` | `[384, 384]` | `float32` | `147,456` | -0.0002 | 0.0848 | -0.6298 | 0.4587 | 32.5687 | 0.0% |
| `static_moe.joint_head_36.4.block.4.bias` | `bias` | `[384]` | `float32` | `384` | 0.0016 | 0.0364 | -0.0910 | 0.0945 | 0.7132 | 0.0% |
| `static_moe.joint_head_36.4.block.5.weight` | `weight` | `[384]` | `float32` | `384` | 0.8847 | 0.0662 | 0.6956 | 1.1534 | 17.3847 | 0.0% |
| `static_moe.joint_head_36.4.block.5.bias` | `bias` | `[384]` | `float32` | `384` | -0.0242 | 0.0388 | -0.1713 | 0.0844 | 0.8948 | 0.0% |
| `static_moe.joint_head_36.5.weight` | `weight` | `[192, 384]` | `float32` | `73,728` | -0.0006 | 0.0867 | -0.4648 | 0.4756 | 23.5286 | 0.0% |
| `static_moe.joint_head_36.5.bias` | `bias` | `[192]` | `float32` | `192` | 0.0011 | 0.0612 | -0.1702 | 0.1492 | 0.8466 | 0.0% |
| `static_moe.joint_head_36.6.weight` | `weight` | `[192]` | `float32` | `192` | 1.2450 | 0.2045 | 0.4128 | 1.5145 | 17.4818 | 0.0% |
| `static_moe.joint_head_36.6.bias` | `bias` | `[192]` | `float32` | `192` | -0.2482 | 0.0700 | -0.4428 | -0.0889 | 3.5724 | 0.0% |
| `static_moe.joint_head_36.9.weight` | `weight` | `[36, 192]` | `float32` | `6,912` | -0.0241 | 0.1416 | -0.5499 | 0.5020 | 11.9437 | 0.0% |
| `static_moe.joint_head_36.9.bias` | `bias` | `[36]` | `float32` | `36` | -0.0086 | 0.0437 | -0.0749 | 0.0752 | 0.2636 | 0.0% |
| `static_moe.domain_router.0.weight` | `weight` | `[192, 282]` | `float32` | `54,144` | -0.0046 | 0.0808 | -0.6306 | 0.6668 | 18.8294 | 0.0% |
| `static_moe.domain_router.0.bias` | `bias` | `[192]` | `float32` | `192` | 0.0074 | 0.0377 | -0.0696 | 0.0921 | 0.5313 | 0.0% |
| `static_moe.domain_router.1.weight` | `weight` | `[192]` | `float32` | `192` | 0.9803 | 0.1471 | 0.3199 | 1.3136 | 13.7351 | 0.0% |
| `static_moe.domain_router.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.1410 | 0.0858 | -0.4997 | -0.0235 | 2.2859 | 0.0% |
| `static_moe.domain_router.4.weight` | `weight` | `[96, 192]` | `float32` | `18,432` | 0.0001 | 0.0845 | -0.4741 | 0.4203 | 11.4749 | 0.0% |
| `static_moe.domain_router.4.bias` | `bias` | `[96]` | `float32` | `96` | 0.0020 | 0.0455 | -0.0894 | 0.0925 | 0.4441 | 0.0% |
| `static_moe.domain_router.5.weight` | `weight` | `[96]` | `float32` | `96` | 0.9938 | 0.1009 | 0.6644 | 1.2087 | 9.7869 | 0.0% |
| `static_moe.domain_router.5.bias` | `bias` | `[96]` | `float32` | `96` | -0.0727 | 0.0528 | -0.3015 | 0.0095 | 0.8790 | 0.0% |
| `static_moe.domain_router.8.weight` | `weight` | `[2, 96]` | `float32` | `192` | -0.0058 | 0.1000 | -0.2867 | 0.2558 | 1.3849 | 0.0% |
| `static_moe.domain_router.8.bias` | `bias` | `[2]` | `float32` | `2` | 0.0652 | 0.0233 | 0.0487 | 0.0816 | 0.0950 | 0.0% |
| `static_moe.static_validity_head.0.weight` | `weight` | `[96, 282]` | `float32` | `27,072` | -0.0012 | 0.0961 | -0.9071 | 0.9982 | 15.8180 | 0.0% |
| `static_moe.static_validity_head.0.bias` | `bias` | `[96]` | `float32` | `96` | 0.0072 | 0.0394 | -0.0596 | 0.0790 | 0.3900 | 0.0% |
| `static_moe.static_validity_head.1.weight` | `weight` | `[96]` | `float32` | `96` | 1.2770 | 0.1523 | 0.9002 | 1.6354 | 12.5996 | 0.0% |
| `static_moe.static_validity_head.1.bias` | `bias` | `[96]` | `float32` | `96` | -0.0488 | 0.0521 | -0.1731 | 0.0486 | 0.6977 | 0.0% |
| `static_moe.static_validity_head.4.weight` | `weight` | `[1, 96]` | `float32` | `96` | -0.0066 | 0.2822 | -0.4854 | 0.5458 | 2.7509 | 0.0% |
| `static_moe.static_validity_head.4.bias` | `bias` | `[1]` | `float32` | `1` | 0.0109 | 0.0000 | 0.0109 | 0.0109 | 0.0109 | 0.0% |
| `dynamic_amrita.pos_emb` | `parameter` | `[1, 32, 160]` | `float32` | `5,120` | 0.0001 | 0.0923 | -0.4624 | 0.5027 | 6.6058 | 0.0% |
| `dynamic_amrita.blend_logit` | `parameter` | `[]` | `float32` | `1` | 0.2552 | 0.0000 | 0.2552 | 0.2552 | 0.2552 | 0.0% |
| `dynamic_amrita.x_mean` | `parameter` | `[316]` | `float32` | `316` | -0.0383 | 0.2966 | -1.0919 | 1.2113 | 5.3074 | 0.6% |
| `dynamic_amrita.x_inv_std` | `parameter` | `[316]` | `float32` | `316` | 172.9242 | 1097.6010 | 0.0589 | 10000.0000 | 19721.5254 | 0.0% |
| `dynamic_amrita.spatial_stem.0.weight` | `weight` | `[80, 316]` | `float32` | `25,280` | -0.0005 | 0.1283 | -1.0790 | 1.0288 | 20.4048 | 0.0% |
| `dynamic_amrita.spatial_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0062 | 0.2048 | -0.8777 | 0.3940 | 1.8211 | 0.0% |
| `dynamic_amrita.spatial_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.1171 | 0.0794 | 0.8566 | 1.3728 | 10.0164 | 0.0% |
| `dynamic_amrita.spatial_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0829 | 0.0753 | -0.2582 | 0.1152 | 0.9989 | 0.0% |
| `dynamic_amrita.motion_stem.0.weight` | `weight` | `[80, 458]` | `float32` | `36,640` | 0.0000 | 0.1310 | -0.7611 | 1.2158 | 25.0732 | 0.0% |
| `dynamic_amrita.motion_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0078 | 0.0676 | -0.1597 | 0.2116 | 0.6048 | 0.0% |
| `dynamic_amrita.motion_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.0839 | 0.0959 | 0.8187 | 1.2608 | 9.7319 | 0.0% |
| `dynamic_amrita.motion_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.1996 | 0.0670 | -0.4046 | -0.0735 | 1.8821 | 0.0% |
| `dynamic_amrita.tcn1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9787 | 0.1164 | 0.6893 | 1.2569 | 12.4662 | 0.0% |
| `dynamic_amrita.tcn1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0971 | 0.0627 | -0.2511 | 0.0778 | 1.4609 | 0.0% |
| `dynamic_amrita.tcn1.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0018 | 0.0995 | -0.4909 | 0.4618 | 19.5046 | 0.0% |
| `dynamic_amrita.tcn1.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0142 | 0.0538 | -0.1058 | 0.1287 | 0.4947 | 0.0% |
| `dynamic_amrita.tcn1.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | 0.0006 | 0.0926 | -0.4443 | 0.4159 | 23.4338 | 0.0% |
| `dynamic_amrita.tcn1.c5.bias` | `bias` | `[80]` | `float32` | `80` | 0.0087 | 0.0529 | -0.1424 | 0.1543 | 0.4762 | 0.0% |
| `dynamic_amrita.tcn1.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | -0.0002 | 0.0954 | -0.4241 | 0.4722 | 26.4429 | 0.0% |
| `dynamic_amrita.tcn1.d2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0028 | 0.0616 | -0.1661 | 0.1455 | 0.7779 | 0.0% |
| `dynamic_amrita.tcn1.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0005 | 0.1002 | -0.4279 | 0.4434 | 22.6621 | 0.0% |
| `dynamic_amrita.tcn1.proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0196 | 0.0721 | -0.1535 | 0.1735 | 0.9425 | 0.0% |
| `dynamic_amrita.tcn1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.8843 | 0.0779 | 0.6359 | 1.1286 | 11.2292 | 0.0% |
| `dynamic_amrita.tcn1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.1829 | 0.0633 | -0.4008 | -0.0375 | 2.4477 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | 0.0018 | 0.1337 | -0.4515 | 0.5740 | 10.6982 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | 0.0377 | 0.1348 | -0.1652 | 0.3331 | 0.8750 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | -0.0243 | 0.1627 | -0.5987 | 0.6280 | 13.1618 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.1297 | 0.1087 | -0.4164 | 0.1774 | 2.1373 | 0.0% |
| `dynamic_amrita.tcn2.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9994 | 0.1082 | 0.6588 | 1.2739 | 12.7146 | 0.0% |
| `dynamic_amrita.tcn2.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0709 | 0.0873 | -0.3483 | 0.1084 | 1.4195 | 0.0% |
| `dynamic_amrita.tcn2.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0012 | 0.0942 | -0.3920 | 0.4014 | 18.4661 | 0.0% |
| `dynamic_amrita.tcn2.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0122 | 0.0484 | -0.0820 | 0.1301 | 0.4441 | 0.0% |
| `dynamic_amrita.tcn2.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | -0.0008 | 0.0902 | -0.4122 | 0.3707 | 22.8162 | 0.0% |
| `dynamic_amrita.tcn2.c5.bias` | `bias` | `[80]` | `float32` | `80` | 0.0003 | 0.0520 | -0.1368 | 0.1242 | 0.4625 | 0.0% |
| `dynamic_amrita.tcn2.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | 0.0015 | 0.0931 | -0.3920 | 0.3846 | 25.7925 | 0.0% |
| `dynamic_amrita.tcn2.d2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0037 | 0.0584 | -0.1711 | 0.1621 | 0.7375 | 0.0% |
| `dynamic_amrita.tcn2.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0015 | 0.0942 | -0.4385 | 0.4008 | 21.3156 | 0.0% |
| `dynamic_amrita.tcn2.proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0036 | 0.0670 | -0.2055 | 0.1843 | 0.8465 | 0.0% |
| `dynamic_amrita.tcn2.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.8881 | 0.0840 | 0.7250 | 1.2678 | 11.2830 | 0.0% |
| `dynamic_amrita.tcn2.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.1531 | 0.0701 | -0.3879 | 0.0238 | 2.1287 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | -0.0104 | 0.1168 | -0.5435 | 0.3972 | 9.3805 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | -0.0241 | 0.1357 | -0.2088 | 0.2995 | 0.8607 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | -0.0060 | 0.1603 | -0.5806 | 0.5964 | 12.8346 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.1053 | 0.1119 | -0.4399 | 0.1169 | 1.9399 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0075 | 0.1479 | -0.6805 | 0.8185 | 41.0364 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0002 | 0.1405 | -0.6206 | 0.6277 | 38.9469 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l0` | `bias` | `[480]` | `float32` | `480` | -0.0027 | 0.1158 | -0.2765 | 0.3299 | 2.5351 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l0` | `bias` | `[480]` | `float32` | `480` | -0.0053 | 0.1201 | -0.3277 | 0.3124 | 2.6317 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0049 | 0.1474 | -0.7816 | 0.7274 | 40.8740 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0013 | 0.1418 | -0.7220 | 0.6177 | 39.3030 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l0_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0040 | 0.1199 | -0.2984 | 0.3517 | 2.6251 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l0_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0059 | 0.1271 | -0.2678 | 0.3928 | 2.7837 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l1` | `weight` | `[480, 320]` | `float32` | `153,600` | 0.0007 | 0.1388 | -0.6643 | 0.6977 | 54.3876 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l1` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0023 | 0.1397 | -0.9046 | 1.0078 | 38.7070 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l1` | `bias` | `[480]` | `float32` | `480` | 0.0088 | 0.1500 | -0.3349 | 0.4668 | 3.2878 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l1` | `bias` | `[480]` | `float32` | `480` | 0.0055 | 0.1482 | -0.2936 | 0.4869 | 3.2464 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l1_reverse` | `weight` | `[480, 320]` | `float32` | `153,600` | -0.0006 | 0.1391 | -0.6876 | 0.6809 | 54.5237 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l1_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0015 | 0.1401 | -0.5980 | 0.7537 | 38.8241 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0187 | 0.1592 | -0.2965 | 0.4912 | 3.5077 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0219 | 0.1578 | -0.3289 | 0.4776 | 3.4864 | 0.0% |
| `dynamic_amrita.gru_attn.0.weight` | `weight` | `[96, 320]` | `float32` | `30,720` | 0.0015 | 0.1240 | -0.4835 | 0.5853 | 21.7399 | 0.0% |
| `dynamic_amrita.gru_attn.0.bias` | `bias` | `[96]` | `float32` | `96` | -0.0262 | 0.1488 | -0.4729 | 0.2577 | 1.4730 | 0.0% |
| `dynamic_amrita.gru_attn.2.weight` | `weight` | `[2, 96]` | `float32` | `192` | -0.0076 | 0.1321 | -0.3318 | 0.3626 | 1.8291 | 0.0% |
| `dynamic_amrita.gru_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0360 | 0.1299 | -0.5283 | 0.3471 | 14.6835 | 0.0% |
| `dynamic_amrita.gru_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 14.8987 | 0.0000 | 14.8987 | 14.8987 | 14.8987 | 0.0% |
| `dynamic_amrita.gru_head.pre.0.weight` | `weight` | `[224, 1280]` | `float32` | `286,720` | -0.0002 | 0.1064 | -0.7086 | 0.5432 | 56.9800 | 0.0% |
| `dynamic_amrita.gru_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | 0.0022 | 0.0282 | -0.1081 | 0.0871 | 0.4227 | 0.0% |
| `dynamic_amrita.gru_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 0.9274 | 0.0978 | 0.6942 | 1.1560 | 13.9570 | 0.0% |
| `dynamic_amrita.gru_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.2597 | 0.0475 | -0.3710 | -0.0918 | 3.9514 | 0.0% |
| `dynamic_amrita.gru_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | 0.0036 | 0.0854 | -0.3679 | 0.3851 | 9.3119 | 0.0% |
| `dynamic_amrita.gru_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | -0.0039 | 0.0543 | -0.1621 | 0.1013 | 0.3923 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | 0.0001 | 0.1149 | -0.5445 | 0.5883 | 31.8453 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | -0.0005 | 0.1277 | -0.4763 | 0.4871 | 2.7944 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | 0.0002 | 0.1181 | -0.4598 | 0.5701 | 18.8894 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0014 | 0.1017 | -0.4301 | 0.3177 | 1.2820 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | 0.0009 | 0.1215 | -0.6237 | 0.7687 | 27.4925 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.1452 | 0.0583 | -0.2955 | 0.0470 | 2.7982 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0023 | 0.1171 | -0.8868 | 0.9464 | 26.5058 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0018 | 0.0519 | -0.1292 | 0.1907 | 0.6547 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.7580 | 0.1295 | 0.3565 | 1.1162 | 9.7266 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0091 | 0.0449 | -0.1191 | 0.1302 | 0.5777 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.8271 | 0.1135 | 0.5785 | 1.1396 | 10.5592 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0019 | 0.2993 | -0.7430 | 0.6205 | 3.7746 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0001 | 0.0984 | -0.4189 | 0.4051 | 27.2738 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | 0.0012 | 0.1239 | -0.5418 | 0.5884 | 2.7108 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | -0.0003 | 0.0591 | -0.3220 | 0.2386 | 9.4493 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | -0.0081 | 0.0580 | -0.2195 | 0.1586 | 0.7386 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | -0.0021 | 0.1298 | -0.5493 | 0.6631 | 29.3776 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.1647 | 0.0535 | -0.2914 | -0.0423 | 3.0966 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0031 | 0.1246 | -0.6427 | 0.5878 | 28.2112 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0035 | 0.0770 | -0.1655 | 0.2576 | 0.9714 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.4501 | 0.0925 | 0.2138 | 0.7156 | 5.8114 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0003 | 0.0458 | -0.1421 | 0.1504 | 0.5775 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.8769 | 0.1064 | 0.5477 | 1.1688 | 11.1724 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0115 | 0.3153 | -0.9407 | 0.7864 | 3.9789 | 0.0% |
| `dynamic_amrita.tf_norm.weight` | `weight` | `[160]` | `float32` | `160` | 0.9782 | 0.1107 | 0.7501 | 1.2794 | 12.4518 | 0.0% |
| `dynamic_amrita.tf_norm.bias` | `bias` | `[160]` | `float32` | `160` | -0.1295 | 0.0678 | -0.3460 | 0.1467 | 1.8483 | 0.0% |
| `dynamic_amrita.tf_attn.0.weight` | `weight` | `[64, 160]` | `float32` | `10,240` | -0.0038 | 0.1322 | -0.5101 | 0.4863 | 13.3799 | 0.0% |
| `dynamic_amrita.tf_attn.0.bias` | `bias` | `[64]` | `float32` | `64` | 0.0485 | 0.2872 | -0.5701 | 0.8356 | 2.3125 | 0.0% |
| `dynamic_amrita.tf_attn.2.weight` | `weight` | `[2, 64]` | `float32` | `128` | 0.0128 | 0.1035 | -0.2037 | 0.2551 | 1.1752 | 0.0% |
| `dynamic_amrita.tf_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0458 | 0.1287 | -0.4928 | 0.3792 | 14.8849 | 0.0% |
| `dynamic_amrita.tf_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 14.9038 | 0.0000 | 14.9038 | 14.9038 | 14.9038 | 0.0% |
| `dynamic_amrita.tf_head.pre.0.weight` | `weight` | `[224, 640]` | `float32` | `143,360` | -0.0004 | 0.1079 | -0.6107 | 0.4740 | 40.8564 | 0.0% |
| `dynamic_amrita.tf_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | 0.0076 | 0.0359 | -0.0740 | 0.1051 | 0.5478 | 0.0% |
| `dynamic_amrita.tf_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 0.9727 | 0.1248 | 0.6821 | 1.3351 | 14.6769 | 0.0% |
| `dynamic_amrita.tf_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.3103 | 0.0531 | -0.4326 | -0.1626 | 4.7112 | 0.0% |
| `dynamic_amrita.tf_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | 0.0005 | 0.0815 | -0.3329 | 0.3692 | 8.8801 | 0.0% |
| `dynamic_amrita.tf_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | 0.0038 | 0.0800 | -0.1681 | 0.3063 | 0.5774 | 0.0% |
| `dynamic_include.lstm.weight_ih_l0` | `weight` | `[1024, 134]` | `float32` | `137,216` | 0.0002 | 0.0360 | -0.0805 | 0.0810 | 13.3279 | 0.0% |
| `dynamic_include.lstm.weight_hh_l0` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0385 | -0.1093 | 0.1074 | 19.7022 | 0.0% |
| `dynamic_include.lstm.bias_ih_l0` | `bias` | `[1024]` | `float32` | `1,024` | 0.0086 | 0.0389 | -0.0844 | 0.0930 | 1.2744 | 0.0% |
| `dynamic_include.lstm.bias_hh_l0` | `bias` | `[1024]` | `float32` | `1,024` | 0.0087 | 0.0386 | -0.0768 | 0.0918 | 1.2659 | 0.0% |
| `dynamic_include.lstm.weight_ih_l0_reverse` | `weight` | `[1024, 134]` | `float32` | `137,216` | 0.0000 | 0.0360 | -0.0798 | 0.0848 | 13.3377 | 0.0% |
| `dynamic_include.lstm.weight_hh_l0_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0001 | 0.0367 | -0.1273 | 0.1232 | 18.8119 | 0.0% |
| `dynamic_include.lstm.bias_ih_l0_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0027 | 0.0376 | -0.0852 | 0.0776 | 1.2053 | 0.0% |
| `dynamic_include.lstm.bias_hh_l0_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0010 | 0.0385 | -0.0928 | 0.0764 | 1.2310 | 0.0% |
| `dynamic_include.lstm.weight_ih_l1` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0001 | 0.0378 | -0.1314 | 0.1358 | 27.3860 | 0.0% |
| `dynamic_include.lstm.weight_hh_l1` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0000 | 0.0372 | -0.1134 | 0.1086 | 19.0444 | 0.0% |
| `dynamic_include.lstm.bias_ih_l1` | `bias` | `[1024]` | `float32` | `1,024` | 0.0043 | 0.0366 | -0.0683 | 0.0821 | 1.1796 | 0.0% |
| `dynamic_include.lstm.bias_hh_l1` | `bias` | `[1024]` | `float32` | `1,024` | 0.0048 | 0.0365 | -0.0664 | 0.0868 | 1.1789 | 0.0% |
| `dynamic_include.lstm.weight_ih_l1_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0001 | 0.0375 | -0.1200 | 0.1519 | 27.1357 | 0.0% |
| `dynamic_include.lstm.weight_hh_l1_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0372 | -0.1047 | 0.1110 | 19.0265 | 0.0% |
| `dynamic_include.lstm.bias_ih_l1_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0036 | 0.0355 | -0.0643 | 0.0840 | 1.1422 | 0.0% |
| `dynamic_include.lstm.bias_hh_l1_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0036 | 0.0363 | -0.0666 | 0.0753 | 1.1656 | 0.0% |
| `dynamic_include.lstm.weight_ih_l2` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0005 | 0.0381 | -0.1210 | 0.1254 | 27.5703 | 0.0% |
| `dynamic_include.lstm.weight_hh_l2` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0001 | 0.0380 | -0.1189 | 0.1138 | 19.4730 | 0.0% |
| `dynamic_include.lstm.bias_ih_l2` | `bias` | `[1024]` | `float32` | `1,024` | 0.0083 | 0.0375 | -0.0760 | 0.0856 | 1.2297 | 0.0% |
| `dynamic_include.lstm.bias_hh_l2` | `bias` | `[1024]` | `float32` | `1,024` | 0.0084 | 0.0379 | -0.0772 | 0.0910 | 1.2427 | 0.0% |
| `dynamic_include.lstm.weight_ih_l2_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0007 | 0.0380 | -0.1300 | 0.1234 | 27.5392 | 0.0% |
| `dynamic_include.lstm.weight_hh_l2_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0004 | 0.0380 | -0.1153 | 0.1129 | 19.4789 | 0.0% |
| `dynamic_include.lstm.bias_ih_l2_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0098 | 0.0372 | -0.0666 | 0.0890 | 1.2320 | 0.0% |
| `dynamic_include.lstm.bias_hh_l2_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0082 | 0.0373 | -0.0690 | 0.0902 | 1.2209 | 0.0% |
| `dynamic_include.lstm.weight_ih_l3` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0004 | 0.0389 | -0.1368 | 0.1335 | 28.1605 | 0.0% |
| `dynamic_include.lstm.weight_hh_l3` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0382 | -0.1214 | 0.1229 | 19.5663 | 0.0% |
| `dynamic_include.lstm.bias_ih_l3` | `bias` | `[1024]` | `float32` | `1,024` | 0.0129 | 0.0389 | -0.0791 | 0.0986 | 1.3107 | 0.0% |
| `dynamic_include.lstm.bias_hh_l3` | `bias` | `[1024]` | `float32` | `1,024` | 0.0138 | 0.0385 | -0.0781 | 0.1239 | 1.3094 | 0.0% |
| `dynamic_include.lstm.weight_ih_l3_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0002 | 0.0384 | -0.1265 | 0.1279 | 27.8352 | 0.0% |
| `dynamic_include.lstm.weight_hh_l3_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0002 | 0.0379 | -0.1157 | 0.1132 | 19.4132 | 0.0% |
| `dynamic_include.lstm.bias_ih_l3_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0097 | 0.0361 | -0.0696 | 0.1007 | 1.1948 | 0.0% |
| `dynamic_include.lstm.bias_hh_l3_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0063 | 0.0373 | -0.0803 | 0.0956 | 1.2110 | 0.0% |
| `dynamic_include.lstm.weight_ih_l4` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0002 | 0.0406 | -0.1544 | 0.1482 | 29.4230 | 0.0% |
| `dynamic_include.lstm.weight_hh_l4` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0014 | 0.0381 | -0.1315 | 0.1358 | 19.5303 | 0.0% |
| `dynamic_include.lstm.bias_ih_l4` | `bias` | `[1024]` | `float32` | `1,024` | 0.0176 | 0.0427 | -0.0796 | 0.1180 | 1.4789 | 0.0% |
| `dynamic_include.lstm.bias_hh_l4` | `bias` | `[1024]` | `float32` | `1,024` | 0.0162 | 0.0409 | -0.0817 | 0.1159 | 1.4073 | 0.0% |
| `dynamic_include.lstm.weight_ih_l4_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0003 | 0.0398 | -0.1510 | 0.1435 | 28.7874 | 0.0% |
| `dynamic_include.lstm.weight_hh_l4_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0011 | 0.0379 | -0.1539 | 0.1468 | 19.4217 | 0.0% |
| `dynamic_include.lstm.bias_ih_l4_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0152 | 0.0383 | -0.0810 | 0.1050 | 1.3183 | 0.0% |
| `dynamic_include.lstm.bias_hh_l4_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0147 | 0.0384 | -0.0722 | 0.1023 | 1.3153 | 0.0% |
| `dynamic_include.l1.weight` | `weight` | `[263, 512]` | `float32` | `134,656` | -0.0086 | 0.0414 | -0.2422 | 0.2591 | 15.5271 | 0.0% |
| `dynamic_include.l1.bias` | `bias` | `[263]` | `float32` | `263` | -0.0016 | 0.0262 | -0.0616 | 0.0508 | 0.4244 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T17:27:58.880556+00:00.</sub>