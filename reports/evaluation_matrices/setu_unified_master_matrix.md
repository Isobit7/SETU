# Model Evaluation Matrix: SETU Consolidated Unified Master Model (Static 36 + Dynamic 287)

> **Model ID:** `setu_unified_master`  
> **Task:** Unified Continuous ISL Recognition (A-Z + 0-9 + 287 Dynamic Signs)  
> **Architecture:** UnifiedMasterModule (MoE 36 MLP + Conv1D-BiLSTM 53 + INCLUDE LSTM 263)  
> **File:** `models\weights\setu_unified_master.pth` (39.01 MB)  
> **Last Modified:** 2026-12-03T00:37:30.698019+00:00  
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
| **Latency Cpu Ms** | **5.7340** | Production SLA Passed |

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
| `dynamic_amrita.pos_emb` | `parameter` | `[1, 32, 160]` | `float32` | `5,120` | 0.0000 | 0.0559 | -0.3010 | 0.3093 | 3.9993 | 0.0% |
| `dynamic_amrita.blend_logit` | `parameter` | `[]` | `float32` | `1` | -0.0921 | 0.0000 | -0.0921 | -0.0921 | 0.0921 | 0.0% |
| `dynamic_amrita.x_mean` | `parameter` | `[316]` | `float32` | `316` | -0.0403 | 0.2948 | -1.0971 | 1.2294 | 5.2812 | 0.6% |
| `dynamic_amrita.x_inv_std` | `parameter` | `[316]` | `float32` | `316` | 127.0036 | 903.4316 | 0.0630 | 10000.0000 | 16192.4824 | 0.0% |
| `dynamic_amrita.spatial_stem.0.weight` | `weight` | `[80, 316]` | `float32` | `25,280` | -0.0003 | 0.0645 | -0.3513 | 0.4430 | 10.2608 | 0.0% |
| `dynamic_amrita.spatial_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0036 | 0.0701 | -0.2579 | 0.1236 | 0.6239 | 0.0% |
| `dynamic_amrita.spatial_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.0731 | 0.0390 | 0.9570 | 1.1375 | 9.6044 | 0.0% |
| `dynamic_amrita.spatial_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0089 | 0.0343 | -0.0870 | 0.0558 | 0.3147 | 0.0% |
| `dynamic_amrita.motion_stem.0.weight` | `weight` | `[80, 458]` | `float32` | `36,640` | 0.0004 | 0.0611 | -0.3977 | 0.4371 | 11.6984 | 0.0% |
| `dynamic_amrita.motion_stem.0.bias` | `bias` | `[80]` | `float32` | `80` | -0.0023 | 0.0397 | -0.0797 | 0.0894 | 0.3538 | 0.0% |
| `dynamic_amrita.motion_stem.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.0441 | 0.0434 | 0.9442 | 1.1893 | 9.3464 | 0.0% |
| `dynamic_amrita.motion_stem.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0406 | 0.0247 | -0.0957 | 0.0062 | 0.4247 | 0.0% |
| `dynamic_amrita.tcn1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9966 | 0.0475 | 0.8296 | 1.1245 | 12.6200 | 0.0% |
| `dynamic_amrita.tcn1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0401 | 0.0278 | -0.1488 | 0.0206 | 0.6167 | 0.0% |
| `dynamic_amrita.tcn1.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0005 | 0.0514 | -0.2090 | 0.2357 | 10.0730 | 0.0% |
| `dynamic_amrita.tcn1.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0047 | 0.0281 | -0.0651 | 0.0572 | 0.2532 | 0.0% |
| `dynamic_amrita.tcn1.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | 0.0004 | 0.0468 | -0.2152 | 0.2286 | 11.8409 | 0.0% |
| `dynamic_amrita.tcn1.c5.bias` | `bias` | `[80]` | `float32` | `80` | 0.0048 | 0.0237 | -0.0450 | 0.0500 | 0.2147 | 0.0% |
| `dynamic_amrita.tcn1.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | -0.0003 | 0.0511 | -0.2559 | 0.2503 | 14.1578 | 0.0% |
| `dynamic_amrita.tcn1.d2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0024 | 0.0295 | -0.0593 | 0.0636 | 0.3736 | 0.0% |
| `dynamic_amrita.tcn1.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0000 | 0.0538 | -0.2197 | 0.2138 | 12.1710 | 0.0% |
| `dynamic_amrita.tcn1.proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0054 | 0.0434 | -0.1032 | 0.1018 | 0.5516 | 0.0% |
| `dynamic_amrita.tcn1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9372 | 0.0377 | 0.8384 | 1.0575 | 11.8643 | 0.0% |
| `dynamic_amrita.tcn1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0810 | 0.0276 | -0.1741 | -0.0188 | 1.0816 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | -0.0024 | 0.0727 | -0.3050 | 0.2531 | 5.8205 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | 0.0102 | 0.0744 | -0.1044 | 0.2060 | 0.4688 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | 0.0049 | 0.1149 | -0.4138 | 0.3094 | 9.2025 | 0.0% |
| `dynamic_amrita.tcn1.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0677 | 0.0927 | -0.2947 | 0.1306 | 1.4488 | 0.0% |
| `dynamic_amrita.tcn2.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 1.0040 | 0.0408 | 0.8755 | 1.1177 | 12.7104 | 0.0% |
| `dynamic_amrita.tcn2.norm1.bias` | `bias` | `[160]` | `float32` | `160` | -0.0253 | 0.0296 | -0.0894 | 0.0458 | 0.4915 | 0.0% |
| `dynamic_amrita.tcn2.c3.weight` | `weight` | `[80, 160, 3]` | `float32` | `38,400` | 0.0004 | 0.0436 | -0.1752 | 0.2238 | 8.5385 | 0.0% |
| `dynamic_amrita.tcn2.c3.bias` | `bias` | `[80]` | `float32` | `80` | 0.0027 | 0.0341 | -0.0687 | 0.0628 | 0.3039 | 0.0% |
| `dynamic_amrita.tcn2.c5.weight` | `weight` | `[80, 160, 5]` | `float32` | `64,000` | 0.0011 | 0.0396 | -0.1600 | 0.1956 | 10.0096 | 0.0% |
| `dynamic_amrita.tcn2.c5.bias` | `bias` | `[80]` | `float32` | `80` | -0.0002 | 0.0273 | -0.0797 | 0.0769 | 0.2425 | 0.0% |
| `dynamic_amrita.tcn2.d2.weight` | `weight` | `[160, 160, 3]` | `float32` | `76,800` | 0.0006 | 0.0435 | -0.1887 | 0.1854 | 12.0510 | 0.0% |
| `dynamic_amrita.tcn2.d2.bias` | `bias` | `[160]` | `float32` | `160` | 0.0010 | 0.0317 | -0.0847 | 0.0745 | 0.3997 | 0.0% |
| `dynamic_amrita.tcn2.proj.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | 0.0005 | 0.0470 | -0.2013 | 0.2072 | 10.6321 | 0.0% |
| `dynamic_amrita.tcn2.proj.bias` | `bias` | `[160]` | `float32` | `160` | -0.0064 | 0.0370 | -0.0808 | 0.0784 | 0.4739 | 0.0% |
| `dynamic_amrita.tcn2.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9597 | 0.0365 | 0.8843 | 1.1018 | 12.1479 | 0.0% |
| `dynamic_amrita.tcn2.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0577 | 0.0290 | -0.1553 | 0.0174 | 0.8168 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.0.weight` | `weight` | `[40, 160]` | `float32` | `6,400` | -0.0019 | 0.0698 | -0.2616 | 0.2771 | 5.5866 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.0.bias` | `bias` | `[40]` | `float32` | `40` | 0.0053 | 0.0804 | -0.1318 | 0.1851 | 0.5033 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.2.weight` | `weight` | `[160, 40]` | `float32` | `6,400` | 0.0050 | 0.1115 | -0.3002 | 0.3039 | 8.9277 | 0.0% |
| `dynamic_amrita.tcn2.se.fc.2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0382 | 0.0949 | -0.2269 | 0.1425 | 1.2908 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0067 | 0.0835 | -0.3434 | 0.3534 | 23.2115 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l0` | `weight` | `[480, 160]` | `float32` | `76,800` | 0.0001 | 0.0831 | -0.3569 | 0.3759 | 23.0191 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l0` | `bias` | `[480]` | `float32` | `480` | -0.0089 | 0.0640 | -0.1828 | 0.1530 | 1.4144 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l0` | `bias` | `[480]` | `float32` | `480` | -0.0102 | 0.0654 | -0.2024 | 0.1753 | 1.4482 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0040 | 0.0828 | -0.3624 | 0.3542 | 22.9620 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l0_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | 0.0003 | 0.0817 | -0.3856 | 0.3378 | 22.6433 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l0_reverse` | `bias` | `[480]` | `float32` | `480` | -0.0059 | 0.0665 | -0.1676 | 0.1749 | 1.4610 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l0_reverse` | `bias` | `[480]` | `float32` | `480` | -0.0046 | 0.0687 | -0.1833 | 0.1981 | 1.5077 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l1` | `weight` | `[480, 320]` | `float32` | `153,600` | -0.0004 | 0.0801 | -0.3727 | 0.3742 | 31.4073 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l1` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0015 | 0.0807 | -0.3277 | 0.3431 | 22.3589 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l1` | `bias` | `[480]` | `float32` | `480` | 0.0068 | 0.0770 | -0.1762 | 0.2644 | 1.6926 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l1` | `bias` | `[480]` | `float32` | `480` | 0.0004 | 0.0751 | -0.1935 | 0.2380 | 1.6446 | 0.0% |
| `dynamic_amrita.gru.weight_ih_l1_reverse` | `weight` | `[480, 320]` | `float32` | `153,600` | -0.0003 | 0.0798 | -0.3631 | 0.3712 | 31.2886 | 0.0% |
| `dynamic_amrita.gru.weight_hh_l1_reverse` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0011 | 0.0809 | -0.3175 | 0.4066 | 22.4318 | 0.0% |
| `dynamic_amrita.gru.bias_ih_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0074 | 0.0760 | -0.1957 | 0.2592 | 1.6718 | 0.0% |
| `dynamic_amrita.gru.bias_hh_l1_reverse` | `bias` | `[480]` | `float32` | `480` | 0.0055 | 0.0763 | -0.1753 | 0.2723 | 1.6747 | 0.0% |
| `dynamic_amrita.gru_attn.0.weight` | `weight` | `[96, 320]` | `float32` | `30,720` | 0.0003 | 0.0672 | -0.2751 | 0.2744 | 11.7803 | 0.0% |
| `dynamic_amrita.gru_attn.0.bias` | `bias` | `[96]` | `float32` | `96` | -0.0015 | 0.0906 | -0.2345 | 0.1888 | 0.8834 | 0.0% |
| `dynamic_amrita.gru_attn.2.weight` | `weight` | `[2, 96]` | `float32` | `192` | -0.0081 | 0.1337 | -0.2341 | 0.2775 | 1.8511 | 0.0% |
| `dynamic_amrita.gru_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0074 | 0.0723 | -0.2514 | 0.2084 | 7.9180 | 0.0% |
| `dynamic_amrita.gru_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 15.6545 | 0.0000 | 15.6545 | 15.6545 | 15.6545 | 0.0% |
| `dynamic_amrita.gru_head.pre.0.weight` | `weight` | `[224, 1280]` | `float32` | `286,720` | -0.0002 | 0.0445 | -0.2220 | 0.2456 | 23.8250 | 0.0% |
| `dynamic_amrita.gru_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | -0.0005 | 0.0188 | -0.0507 | 0.0453 | 0.2809 | 0.0% |
| `dynamic_amrita.gru_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 1.0050 | 0.0434 | 0.8695 | 1.1177 | 15.0555 | 0.0% |
| `dynamic_amrita.gru_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.0923 | 0.0173 | -0.1392 | -0.0502 | 1.4051 | 0.0% |
| `dynamic_amrita.gru_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | 0.0007 | 0.0513 | -0.1863 | 0.2674 | 5.5943 | 0.0% |
| `dynamic_amrita.gru_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | 0.0026 | 0.0434 | -0.0796 | 0.0745 | 0.3137 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0001 | 0.0793 | -0.3122 | 0.2835 | 21.9658 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | -0.0016 | 0.0556 | -0.1913 | 0.2721 | 1.2171 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | -0.0002 | 0.0681 | -0.2273 | 0.2349 | 10.9005 | 0.0% |
| `dynamic_amrita.transformer.layers.0.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | 0.0008 | 0.0346 | -0.1441 | 0.1240 | 0.4366 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | 0.0008 | 0.0690 | -0.3103 | 0.3821 | 15.6188 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.0721 | 0.0487 | -0.1775 | 0.0380 | 1.5553 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0007 | 0.0550 | -0.3366 | 0.2970 | 12.4555 | 0.0% |
| `dynamic_amrita.transformer.layers.0.linear2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0042 | 0.0358 | -0.0833 | 0.0968 | 0.4540 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.9808 | 0.0634 | 0.8037 | 1.1386 | 12.4322 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0027 | 0.0249 | -0.0612 | 0.0654 | 0.3155 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9717 | 0.0710 | 0.8211 | 1.2484 | 12.3235 | 0.0% |
| `dynamic_amrita.transformer.layers.0.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0033 | 0.1317 | -0.3878 | 0.3002 | 1.6607 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.in_proj_weight` | `weight` | `[480, 160]` | `float32` | `76,800` | -0.0000 | 0.0711 | -0.3014 | 0.2613 | 19.7043 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.in_proj_bias` | `bias` | `[480]` | `float32` | `480` | -0.0015 | 0.0422 | -0.1629 | 0.1512 | 0.9232 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.out_proj.weight` | `weight` | `[160, 160]` | `float32` | `25,600` | -0.0001 | 0.0503 | -0.1558 | 0.1612 | 8.0475 | 0.0% |
| `dynamic_amrita.transformer.layers.1.self_attn.out_proj.bias` | `bias` | `[160]` | `float32` | `160` | -0.0028 | 0.0192 | -0.0597 | 0.0510 | 0.2449 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear1.weight` | `weight` | `[320, 160]` | `float32` | `51,200` | 0.0002 | 0.0657 | -0.2752 | 0.2985 | 14.8770 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear1.bias` | `bias` | `[320]` | `float32` | `320` | -0.0911 | 0.0491 | -0.2043 | 0.0188 | 1.8504 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear2.weight` | `weight` | `[160, 320]` | `float32` | `51,200` | -0.0008 | 0.0503 | -0.2453 | 0.2054 | 11.3719 | 0.0% |
| `dynamic_amrita.transformer.layers.1.linear2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0054 | 0.0447 | -0.1116 | 0.1091 | 0.5679 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm1.weight` | `weight` | `[160]` | `float32` | `160` | 0.8693 | 0.0460 | 0.7513 | 0.9965 | 11.0109 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm1.bias` | `bias` | `[160]` | `float32` | `160` | 0.0021 | 0.0400 | -0.1115 | 0.1326 | 0.5050 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm2.weight` | `weight` | `[160]` | `float32` | `160` | 0.9363 | 0.0646 | 0.8200 | 1.2792 | 11.8708 | 0.0% |
| `dynamic_amrita.transformer.layers.1.norm2.bias` | `bias` | `[160]` | `float32` | `160` | -0.0022 | 0.1774 | -0.5984 | 0.3925 | 2.2366 | 0.0% |
| `dynamic_amrita.tf_norm.weight` | `weight` | `[160]` | `float32` | `160` | 0.9941 | 0.0504 | 0.8907 | 1.1205 | 12.5904 | 0.0% |
| `dynamic_amrita.tf_norm.bias` | `bias` | `[160]` | `float32` | `160` | -0.0521 | 0.0409 | -0.1536 | 0.0693 | 0.8370 | 0.0% |
| `dynamic_amrita.tf_attn.0.weight` | `weight` | `[64, 160]` | `float32` | `10,240` | -0.0003 | 0.0767 | -0.2766 | 0.2929 | 7.7616 | 0.0% |
| `dynamic_amrita.tf_attn.0.bias` | `bias` | `[64]` | `float32` | `64` | 0.0090 | 0.1093 | -0.2472 | 0.2512 | 0.8702 | 0.0% |
| `dynamic_amrita.tf_attn.2.weight` | `weight` | `[2, 64]` | `float32` | `128` | 0.0124 | 0.1021 | -0.2498 | 0.2352 | 1.1586 | 0.0% |
| `dynamic_amrita.tf_head.weight_cos` | `weight` | `[53, 224]` | `float32` | `11,872` | -0.0115 | 0.0715 | -0.2693 | 0.2077 | 7.8848 | 0.0% |
| `dynamic_amrita.tf_head.scale_cos` | `parameter` | `[]` | `float32` | `1` | 15.7904 | 0.0000 | 15.7904 | 15.7904 | 15.7904 | 0.0% |
| `dynamic_amrita.tf_head.pre.0.weight` | `weight` | `[224, 640]` | `float32` | `143,360` | -0.0001 | 0.0473 | -0.1985 | 0.2199 | 17.8963 | 0.0% |
| `dynamic_amrita.tf_head.pre.0.bias` | `bias` | `[224]` | `float32` | `224` | 0.0035 | 0.0265 | -0.0516 | 0.0644 | 0.3988 | 0.0% |
| `dynamic_amrita.tf_head.pre.1.weight` | `weight` | `[224]` | `float32` | `224` | 1.0098 | 0.0610 | 0.9021 | 1.2014 | 15.1414 | 0.0% |
| `dynamic_amrita.tf_head.pre.1.bias` | `bias` | `[224]` | `float32` | `224` | -0.1181 | 0.0213 | -0.2262 | -0.0633 | 1.7958 | 0.0% |
| `dynamic_amrita.tf_head.linear_bias.weight` | `bias` | `[53, 224]` | `float32` | `11,872` | -0.0036 | 0.0536 | -0.2222 | 0.2445 | 5.8475 | 0.0% |
| `dynamic_amrita.tf_head.linear_bias.bias` | `bias` | `[53]` | `float32` | `53` | 0.0083 | 0.0398 | -0.0781 | 0.0682 | 0.2930 | 0.0% |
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

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.967388+00:00.</sub>