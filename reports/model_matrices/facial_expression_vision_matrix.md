# Model Evaluation Matrix: Facial Expression Meaning-Shift Vision Net (EfficientNet-B0)

> **Model ID:** `facial_expression_vision`  
> **Task:** Multimodal RGB Face Crop Meaning-Shift Classification (6-Class)  
> **Architecture:** ViT-Distilled EfficientNet-B0 Vision Backbone (160x160x3 RGB -> 6)  
> **File:** `models\weights\facial_expression_vision.pth` (31.86 MB)  
> **Last Modified:** 2026-12-09T15:25:59.666470+00:00  
> **Total Parameters:** `8,307,819` (8,189,144 weights, 50,864 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.00035` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Dropout** | `0.25` | Training specification |
| **Epochs** | `12` | Training specification |
| **Img Size** | `160` | Training specification |
| **Distillation** | `ViT KL + Focal` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.8044** | Production SLA Passed |
| **Val Accuracy** | **0.7952** | Production SLA Passed |
| **Macro F1** | **0.7714** | Production SLA Passed |
| **Rafdb Test Accuracy** | **0.8207** | Production SLA Passed |
| **Affectnet Val Accuracy** | **0.7948** | Production SLA Passed |
| **Multimodal Fusion 600 Accuracy** | **0.8367** | Production SLA Passed |
| **Onnx Size Kb** | **15683.0400** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rgb_mean` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 0.4490 | 0.0400 | 0.4060 | 0.4850 | 0.7797 | 0.0% |
| `rgb_inv_std` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 4.4252 | 0.0515 | 4.3668 | 4.4643 | 7.6650 | 0.0% |
| `vec_mean` | `parameter` | `[84]` | `float32` | `84` | 0.1404 | 0.2144 | -0.1279 | 1.2917 | 2.3388 | 0.0% |
| `vec_inv_std` | `parameter` | `[84]` | `float32` | `84` | 763.1146 | 2585.9270 | 3.0701 | 10000.0000 | 24575.1816 | 0.0% |
| `backbone.conv_stem.weight` | `weight` | `[32, 3, 3, 3]` | `float32` | `864` | 0.0344 | 0.6991 | -3.3092 | 3.2037 | 20.5637 | 0.0% |
| `backbone.bn1.weight` | `weight` | `[32]` | `float32` | `32` | 3.4580 | 2.4819 | 0.4410 | 8.6650 | 23.9497 | 0.0% |
| `backbone.bn1.bias` | `bias` | `[32]` | `float32` | `32` | 2.0435 | 6.9853 | -14.0367 | 14.1245 | 40.5739 | 0.0% |
| `backbone.bn1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | -0.0335 | 0.9273 | -2.3592 | 2.8373 | 5.1666 | 0.0% |
| `backbone.bn1.running_var` | `running_var` | `[32]` | `float32` | `32` | 35.3895 | 57.8407 | 1.0745 | 250.7717 | 379.1956 | 0.0% |
| `backbone.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.0.0.conv_dw.weight` | `weight` | `[32, 1, 3, 3]` | `float32` | `288` | 0.0196 | 0.8736 | -3.3938 | 4.2100 | 14.8030 | 0.0% |
| `backbone.blocks.0.0.bn1.weight` | `weight` | `[32]` | `float32` | `32` | 2.2544 | 1.9036 | -1.3173 | 7.4378 | 16.5821 | 0.0% |
| `backbone.blocks.0.0.bn1.bias` | `bias` | `[32]` | `float32` | `32` | 3.6084 | 6.6284 | -7.5215 | 25.1831 | 42.1743 | 0.0% |
| `backbone.blocks.0.0.bn1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | -1.1583 | 8.6670 | -38.4577 | 22.2663 | 48.6987 | 0.0% |
| `backbone.blocks.0.0.bn1.running_var` | `running_var` | `[32]` | `float32` | `32` | 31.7205 | 60.3019 | 0.0054 | 243.7992 | 380.6889 | 0.0% |
| `backbone.blocks.0.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.0.0.se.conv_reduce.weight` | `weight` | `[8, 32, 1, 1]` | `float32` | `256` | -0.0118 | 0.2725 | -1.4226 | 1.1434 | 4.3554 | 0.0% |
| `backbone.blocks.0.0.se.conv_reduce.bias` | `bias` | `[8]` | `float32` | `8` | 0.0154 | 0.0145 | -0.0135 | 0.0269 | 0.0581 | 0.0% |
| `backbone.blocks.0.0.se.conv_expand.weight` | `weight` | `[32, 8, 1, 1]` | `float32` | `256` | 0.0912 | 0.2057 | -0.4530 | 0.5791 | 3.5952 | 0.0% |
| `backbone.blocks.0.0.se.conv_expand.bias` | `bias` | `[32]` | `float32` | `32` | 0.1188 | 0.1609 | -0.3162 | 0.4238 | 1.1197 | 0.0% |
| `backbone.blocks.0.0.conv_pw.weight` | `weight` | `[16, 32, 1, 1]` | `float32` | `512` | 0.0330 | 0.5924 | -2.2832 | 3.3449 | 13.4112 | 0.0% |
| `backbone.blocks.0.0.bn2.weight` | `weight` | `[16]` | `float32` | `16` | 11.9699 | 7.5952 | 0.4462 | 28.5905 | 56.1941 | 0.0% |
| `backbone.blocks.0.0.bn2.bias` | `bias` | `[16]` | `float32` | `16` | 1.7188 | 8.1550 | -6.9724 | 20.9632 | 32.3239 | 0.0% |
| `backbone.blocks.0.0.bn2.running_mean` | `running_mean` | `[16]` | `float32` | `16` | 6.3866 | 30.8314 | -54.5775 | 47.3185 | 122.1114 | 0.0% |
| `backbone.blocks.0.0.bn2.running_var` | `running_var` | `[16]` | `float32` | `16` | 207.9864 | 249.1095 | 40.7591 | 923.0318 | 1273.9573 | 0.0% |
| `backbone.blocks.0.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.0.1.conv_dw.weight` | `weight` | `[16, 1, 3, 3]` | `float32` | `144` | 0.0067 | 0.4841 | -1.8634 | 1.9024 | 5.7890 | 0.0% |
| `backbone.blocks.0.1.bn1.weight` | `weight` | `[16]` | `float32` | `16` | 2.4949 | 1.3173 | 0.4092 | 6.0957 | 11.2080 | 0.0% |
| `backbone.blocks.0.1.bn1.bias` | `bias` | `[16]` | `float32` | `16` | 3.3526 | 4.0811 | -2.9105 | 12.3652 | 20.7286 | 0.0% |
| `backbone.blocks.0.1.bn1.running_mean` | `running_mean` | `[16]` | `float32` | `16` | -0.6799 | 3.7169 | -8.6576 | 5.2619 | 14.6499 | 0.0% |
| `backbone.blocks.0.1.bn1.running_var` | `running_var` | `[16]` | `float32` | `16` | 292.3982 | 816.5255 | 1.0754 | 3344.5488 | 3371.7434 | 0.0% |
| `backbone.blocks.0.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.0.1.se.conv_reduce.weight` | `weight` | `[4, 16, 1, 1]` | `float32` | `64` | -0.1017 | 0.3501 | -1.0692 | 0.7164 | 2.8958 | 0.0% |
| `backbone.blocks.0.1.se.conv_reduce.bias` | `bias` | `[4]` | `float32` | `4` | 0.0081 | 0.0258 | -0.0244 | 0.0373 | 0.0475 | 0.0% |
| `backbone.blocks.0.1.se.conv_expand.weight` | `weight` | `[16, 4, 1, 1]` | `float32` | `64` | 0.0313 | 0.4893 | -1.0461 | 1.4654 | 3.8916 | 0.0% |
| `backbone.blocks.0.1.se.conv_expand.bias` | `bias` | `[16]` | `float32` | `16` | 0.1153 | 0.4763 | -0.6852 | 0.9834 | 1.9015 | 0.0% |
| `backbone.blocks.0.1.conv_pw.weight` | `weight` | `[16, 16, 1, 1]` | `float32` | `256` | -0.0506 | 0.4885 | -1.9736 | 1.4573 | 7.8433 | 0.0% |
| `backbone.blocks.0.1.bn2.weight` | `weight` | `[16]` | `float32` | `16` | 10.7615 | 6.1235 | 1.9361 | 26.3224 | 49.1469 | 0.0% |
| `backbone.blocks.0.1.bn2.bias` | `bias` | `[16]` | `float32` | `16` | 0.0570 | 4.1558 | -6.0707 | 12.0480 | 16.0969 | 0.0% |
| `backbone.blocks.0.1.bn2.running_mean` | `running_mean` | `[16]` | `float32` | `16` | -1.8065 | 9.8836 | -22.7748 | 15.5736 | 38.9550 | 0.0% |
| `backbone.blocks.0.1.bn2.running_var` | `running_var` | `[16]` | `float32` | `16` | 24.1298 | 28.1351 | 1.1209 | 96.5890 | 145.5670 | 0.0% |
| `backbone.blocks.0.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.0.conv_pw.weight` | `weight` | `[96, 16, 1, 1]` | `float32` | `1,536` | 0.0112 | 0.3894 | -2.2899 | 1.9320 | 15.2616 | 0.0% |
| `backbone.blocks.1.0.bn1.weight` | `weight` | `[96]` | `float32` | `96` | 2.3148 | 3.0385 | -1.7017 | 12.4376 | 37.3025 | 0.0% |
| `backbone.blocks.1.0.bn1.bias` | `bias` | `[96]` | `float32` | `96` | 1.8927 | 2.1897 | -4.5016 | 10.2042 | 28.2737 | 0.0% |
| `backbone.blocks.1.0.bn1.running_mean` | `running_mean` | `[96]` | `float32` | `96` | -1.2670 | 13.4139 | -31.7117 | 42.4878 | 131.3305 | 0.0% |
| `backbone.blocks.1.0.bn1.running_var` | `running_var` | `[96]` | `float32` | `96` | 255.2696 | 248.4365 | 32.1999 | 1257.7125 | 3481.2458 | 0.0% |
| `backbone.blocks.1.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.0.conv_dw.weight` | `weight` | `[96, 1, 3, 3]` | `float32` | `864` | -0.0264 | 0.3951 | -1.2199 | 1.3821 | 11.6326 | 0.0% |
| `backbone.blocks.1.0.bn2.weight` | `weight` | `[96]` | `float32` | `96` | 6.4644 | 2.7272 | -3.2624 | 10.9828 | 68.6899 | 0.0% |
| `backbone.blocks.1.0.bn2.bias` | `bias` | `[96]` | `float32` | `96` | 3.2707 | 7.3278 | -18.1565 | 31.9248 | 78.2823 | 0.0% |
| `backbone.blocks.1.0.bn2.running_mean` | `running_mean` | `[96]` | `float32` | `96` | -2.2617 | 7.0306 | -36.5535 | 11.9534 | 72.0202 | 0.0% |
| `backbone.blocks.1.0.bn2.running_var` | `running_var` | `[96]` | `float32` | `96` | 20.8200 | 57.6569 | 0.0081 | 374.1901 | 597.8491 | 0.0% |
| `backbone.blocks.1.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.0.se.conv_reduce.weight` | `weight` | `[4, 96, 1, 1]` | `float32` | `384` | -0.0038 | 0.1569 | -0.7863 | 0.6362 | 3.0721 | 0.0% |
| `backbone.blocks.1.0.se.conv_reduce.bias` | `bias` | `[4]` | `float32` | `4` | -0.0000 | 0.0120 | -0.0104 | 0.0144 | 0.0208 | 0.0% |
| `backbone.blocks.1.0.se.conv_expand.weight` | `weight` | `[96, 4, 1, 1]` | `float32` | `384` | 0.1149 | 0.1457 | -0.2472 | 0.8499 | 3.6334 | 0.0% |
| `backbone.blocks.1.0.se.conv_expand.bias` | `bias` | `[96]` | `float32` | `96` | 0.0837 | 0.1291 | -0.2678 | 0.5171 | 1.5021 | 0.0% |
| `backbone.blocks.1.0.conv_pwl.weight` | `weight` | `[24, 96, 1, 1]` | `float32` | `2,304` | -0.0142 | 0.3968 | -3.0839 | 2.7705 | 19.0553 | 0.0% |
| `backbone.blocks.1.0.bn3.weight` | `weight` | `[24]` | `float32` | `24` | 11.8604 | 2.5014 | 6.2601 | 17.8477 | 59.3291 | 0.0% |
| `backbone.blocks.1.0.bn3.bias` | `bias` | `[24]` | `float32` | `24` | 0.1610 | 0.5486 | -1.0956 | 1.7820 | 2.7467 | 0.0% |
| `backbone.blocks.1.0.bn3.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -13.7424 | 43.2889 | -107.2638 | 56.9112 | 218.2496 | 0.0% |
| `backbone.blocks.1.0.bn3.running_var` | `running_var` | `[24]` | `float32` | `24` | 560.1009 | 634.1650 | 120.3384 | 3186.5371 | 4096.2070 | 0.0% |
| `backbone.blocks.1.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.1.conv_pw.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | -0.0008 | 0.2686 | -1.7397 | 1.5490 | 15.7863 | 0.0% |
| `backbone.blocks.1.1.bn1.weight` | `weight` | `[144]` | `float32` | `144` | 1.7954 | 1.5910 | -1.3134 | 6.5902 | 28.7426 | 0.0% |
| `backbone.blocks.1.1.bn1.bias` | `bias` | `[144]` | `float32` | `144` | 0.6944 | 2.0802 | -4.7452 | 6.2205 | 26.2341 | 0.0% |
| `backbone.blocks.1.1.bn1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | 0.0162 | 1.0362 | -3.4468 | 2.6611 | 12.3928 | 0.0% |
| `backbone.blocks.1.1.bn1.running_var` | `running_var` | `[144]` | `float32` | `144` | 363.8726 | 354.7469 | 54.0758 | 2770.4680 | 6087.8530 | 0.0% |
| `backbone.blocks.1.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.1.conv_dw.weight` | `weight` | `[144, 1, 3, 3]` | `float32` | `1,296` | 0.0160 | 0.3424 | -1.5659 | 1.5410 | 12.3355 | 0.0% |
| `backbone.blocks.1.1.bn2.weight` | `weight` | `[144]` | `float32` | `144` | 1.8249 | 0.8623 | 0.3707 | 5.7867 | 24.2048 | 0.0% |
| `backbone.blocks.1.1.bn2.bias` | `bias` | `[144]` | `float32` | `144` | -0.1435 | 1.4139 | -5.9463 | 2.2869 | 16.9950 | 0.0% |
| `backbone.blocks.1.1.bn2.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.1665 | 1.6472 | -8.2982 | 4.4538 | 19.7984 | 0.0% |
| `backbone.blocks.1.1.bn2.running_var` | `running_var` | `[144]` | `float32` | `144` | 2.7479 | 7.2646 | 0.0014 | 48.3273 | 92.9198 | 0.0% |
| `backbone.blocks.1.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.1.se.conv_reduce.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0389 | 0.2354 | -1.2998 | 0.8905 | 7.0105 | 0.0% |
| `backbone.blocks.1.1.se.conv_reduce.bias` | `bias` | `[6]` | `float32` | `6` | 0.0201 | 0.0869 | -0.0915 | 0.1566 | 0.2005 | 0.0% |
| `backbone.blocks.1.1.se.conv_expand.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | 0.0157 | 0.2872 | -1.4183 | 1.9089 | 8.4490 | 0.0% |
| `backbone.blocks.1.1.se.conv_expand.bias` | `bias` | `[144]` | `float32` | `144` | -0.0575 | 0.3905 | -1.2264 | 0.7842 | 4.7208 | 0.0% |
| `backbone.blocks.1.1.conv_pwl.weight` | `weight` | `[24, 144, 1, 1]` | `float32` | `3,456` | -0.0002 | 0.2510 | -1.2622 | 1.4181 | 14.7525 | 0.0% |
| `backbone.blocks.1.1.bn3.weight` | `weight` | `[24]` | `float32` | `24` | 6.6664 | 3.2639 | 0.6851 | 14.4459 | 36.2162 | 0.0% |
| `backbone.blocks.1.1.bn3.bias` | `bias` | `[24]` | `float32` | `24` | 0.0911 | 3.6089 | -7.0769 | 7.8906 | 17.3136 | 0.0% |
| `backbone.blocks.1.1.bn3.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -0.0649 | 1.2855 | -2.3248 | 2.4206 | 6.1732 | 0.0% |
| `backbone.blocks.1.1.bn3.running_var` | `running_var` | `[24]` | `float32` | `24` | 3.9126 | 1.0815 | 1.7830 | 6.3643 | 19.8573 | 0.0% |
| `backbone.blocks.1.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.2.conv_pw.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | 0.0089 | 0.2551 | -1.5807 | 2.2970 | 15.0011 | 0.0% |
| `backbone.blocks.1.2.bn1.weight` | `weight` | `[144]` | `float32` | `144` | 1.5786 | 1.1499 | -0.5683 | 5.7998 | 23.4083 | 0.0% |
| `backbone.blocks.1.2.bn1.bias` | `bias` | `[144]` | `float32` | `144` | 0.8684 | 1.7290 | -6.4657 | 6.1087 | 23.1534 | 0.0% |
| `backbone.blocks.1.2.bn1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.7198 | 3.7791 | -19.5160 | 9.6272 | 46.0100 | 0.0% |
| `backbone.blocks.1.2.bn1.running_var` | `running_var` | `[144]` | `float32` | `144` | 369.7466 | 149.2646 | 69.5003 | 828.5151 | 4782.5347 | 0.0% |
| `backbone.blocks.1.2.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.2.conv_dw.weight` | `weight` | `[144, 1, 3, 3]` | `float32` | `1,296` | 0.0194 | 0.3223 | -1.7141 | 1.3458 | 11.6203 | 0.0% |
| `backbone.blocks.1.2.bn2.weight` | `weight` | `[144]` | `float32` | `144` | 1.7707 | 1.2987 | -3.1118 | 7.4595 | 26.3186 | 0.0% |
| `backbone.blocks.1.2.bn2.bias` | `bias` | `[144]` | `float32` | `144` | -0.4779 | 1.3629 | -10.1910 | 2.0540 | 17.2772 | 0.0% |
| `backbone.blocks.1.2.bn2.running_mean` | `running_mean` | `[144]` | `float32` | `144` | 0.0761 | 1.7745 | -9.4860 | 6.4134 | 21.2401 | 0.0% |
| `backbone.blocks.1.2.bn2.running_var` | `running_var` | `[144]` | `float32` | `144` | 1.5388 | 3.0768 | 0.0015 | 19.1834 | 41.1667 | 0.0% |
| `backbone.blocks.1.2.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.1.2.se.conv_reduce.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | 0.0094 | 0.2754 | -1.6623 | 1.1217 | 8.0956 | 0.0% |
| `backbone.blocks.1.2.se.conv_reduce.bias` | `bias` | `[6]` | `float32` | `6` | 0.0955 | 0.0635 | -0.0021 | 0.1613 | 0.2737 | 0.0% |
| `backbone.blocks.1.2.se.conv_expand.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | 0.0013 | 0.2714 | -1.0748 | 0.9791 | 7.9726 | 0.0% |
| `backbone.blocks.1.2.se.conv_expand.bias` | `bias` | `[144]` | `float32` | `144` | -0.1094 | 0.3545 | -1.1434 | 1.1573 | 4.4376 | 0.0% |
| `backbone.blocks.1.2.conv_pwl.weight` | `weight` | `[24, 144, 1, 1]` | `float32` | `3,456` | 0.0009 | 0.2294 | -1.0733 | 1.4509 | 13.4858 | 0.0% |
| `backbone.blocks.1.2.bn3.weight` | `weight` | `[24]` | `float32` | `24` | 4.3712 | 2.0381 | 0.5231 | 7.9809 | 23.5398 | 0.0% |
| `backbone.blocks.1.2.bn3.bias` | `bias` | `[24]` | `float32` | `24` | 0.4734 | 1.7229 | -2.0943 | 4.9574 | 8.5822 | 0.0% |
| `backbone.blocks.1.2.bn3.running_mean` | `running_mean` | `[24]` | `float32` | `24` | 0.2275 | 0.9862 | -2.7517 | 1.6378 | 4.8594 | 0.0% |
| `backbone.blocks.1.2.bn3.running_var` | `running_var` | `[24]` | `float32` | `24` | 1.3161 | 0.4995 | 0.8934 | 3.4651 | 6.8782 | 0.0% |
| `backbone.blocks.1.2.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.0.conv_pw.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | 0.0011 | 0.3653 | -4.0319 | 3.0403 | 21.4701 | 0.0% |
| `backbone.blocks.2.0.bn1.weight` | `weight` | `[144]` | `float32` | `144` | 1.0174 | 0.9251 | -0.1399 | 5.8422 | 16.4755 | 0.0% |
| `backbone.blocks.2.0.bn1.bias` | `bias` | `[144]` | `float32` | `144` | 0.1723 | 1.7745 | -8.1436 | 12.3347 | 21.3205 | 0.0% |
| `backbone.blocks.2.0.bn1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -1.0553 | 6.5381 | -18.8892 | 20.8096 | 79.2037 | 0.0% |
| `backbone.blocks.2.0.bn1.running_var` | `running_var` | `[144]` | `float32` | `144` | 928.6345 | 592.2873 | 234.7994 | 2924.5591 | 13203.9814 | 0.0% |
| `backbone.blocks.2.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.0.conv_dw.weight` | `weight` | `[144, 1, 5, 5]` | `float32` | `3,600` | 0.0208 | 0.2576 | -1.5253 | 1.8043 | 15.5046 | 0.0% |
| `backbone.blocks.2.0.bn2.weight` | `weight` | `[144]` | `float32` | `144` | 1.8932 | 0.7813 | 0.8346 | 6.6656 | 24.5649 | 0.0% |
| `backbone.blocks.2.0.bn2.bias` | `bias` | `[144]` | `float32` | `144` | 1.9689 | 2.8928 | -4.3782 | 13.1453 | 41.8915 | 0.0% |
| `backbone.blocks.2.0.bn2.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.4718 | 4.2094 | -33.0920 | 15.6542 | 50.6542 | 0.0% |
| `backbone.blocks.2.0.bn2.running_var` | `running_var` | `[144]` | `float32` | `144` | 4.9146 | 14.4035 | 0.0054 | 90.2405 | 182.0570 | 0.0% |
| `backbone.blocks.2.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.0.se.conv_reduce.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0128 | 0.1064 | -0.5810 | 0.5719 | 3.1475 | 0.0% |
| `backbone.blocks.2.0.se.conv_reduce.bias` | `bias` | `[6]` | `float32` | `6` | 0.0038 | 0.0161 | -0.0168 | 0.0204 | 0.0373 | 0.0% |
| `backbone.blocks.2.0.se.conv_expand.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | -0.0695 | 0.1509 | -1.0289 | 0.3500 | 4.8815 | 0.0% |
| `backbone.blocks.2.0.se.conv_expand.bias` | `bias` | `[144]` | `float32` | `144` | 0.0181 | 0.3697 | -0.9126 | 0.9449 | 4.4261 | 0.0% |
| `backbone.blocks.2.0.conv_pwl.weight` | `weight` | `[48, 144, 1, 1]` | `float32` | `6,912` | 0.0113 | 0.2923 | -2.1569 | 3.8725 | 24.3203 | 0.0% |
| `backbone.blocks.2.0.bn3.weight` | `weight` | `[48]` | `float32` | `48` | 9.4902 | 2.0383 | 4.2184 | 14.9495 | 67.2185 | 0.0% |
| `backbone.blocks.2.0.bn3.bias` | `bias` | `[48]` | `float32` | `48` | 0.0283 | 0.1431 | -0.2860 | 0.3079 | 1.0003 | 0.0% |
| `backbone.blocks.2.0.bn3.running_mean` | `running_mean` | `[48]` | `float32` | `48` | 1.8814 | 6.5859 | -17.3272 | 17.1547 | 46.9946 | 0.0% |
| `backbone.blocks.2.0.bn3.running_var` | `running_var` | `[48]` | `float32` | `48` | 13.4714 | 16.7968 | 2.2081 | 71.7146 | 148.2271 | 0.0% |
| `backbone.blocks.2.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.1.conv_pw.weight` | `weight` | `[288, 48, 1, 1]` | `float32` | `13,824` | -0.0057 | 0.1788 | -1.2825 | 1.5824 | 21.0294 | 0.0% |
| `backbone.blocks.2.1.bn1.weight` | `weight` | `[288]` | `float32` | `288` | 0.9840 | 0.8910 | -3.6105 | 5.5550 | 22.5106 | 0.0% |
| `backbone.blocks.2.1.bn1.bias` | `bias` | `[288]` | `float32` | `288` | 0.3825 | 1.1804 | -3.8001 | 4.5633 | 21.0243 | 0.0% |
| `backbone.blocks.2.1.bn1.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -0.0585 | 0.1824 | -0.6868 | 0.7097 | 3.2458 | 0.0% |
| `backbone.blocks.2.1.bn1.running_var` | `running_var` | `[288]` | `float32` | `288` | 209.9227 | 88.7539 | 40.0760 | 603.0415 | 3866.8105 | 0.0% |
| `backbone.blocks.2.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.1.conv_dw.weight` | `weight` | `[288, 1, 5, 5]` | `float32` | `7,200` | 0.0047 | 0.2027 | -1.4432 | 1.5723 | 17.2073 | 0.0% |
| `backbone.blocks.2.1.bn2.weight` | `weight` | `[288]` | `float32` | `288` | 1.4391 | 0.8502 | -2.4051 | 5.1661 | 28.3533 | 0.0% |
| `backbone.blocks.2.1.bn2.bias` | `bias` | `[288]` | `float32` | `288` | -0.6665 | 1.0446 | -3.8253 | 1.6235 | 21.0028 | 0.0% |
| `backbone.blocks.2.1.bn2.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -0.2420 | 1.3427 | -7.8086 | 5.8187 | 23.1138 | 0.0% |
| `backbone.blocks.2.1.bn2.running_var` | `running_var` | `[288]` | `float32` | `288` | 1.2264 | 2.9639 | 0.0044 | 27.6108 | 54.3538 | 0.0% |
| `backbone.blocks.2.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.1.se.conv_reduce.weight` | `weight` | `[12, 288, 1, 1]` | `float32` | `3,456` | -0.0004 | 0.1620 | -1.0085 | 1.1803 | 9.5198 | 0.0% |
| `backbone.blocks.2.1.se.conv_reduce.bias` | `bias` | `[12]` | `float32` | `12` | 0.0885 | 0.0349 | 0.0400 | 0.1652 | 0.3278 | 0.0% |
| `backbone.blocks.2.1.se.conv_expand.weight` | `weight` | `[288, 12, 1, 1]` | `float32` | `3,456` | 0.0014 | 0.1835 | -1.4857 | 1.0483 | 10.7846 | 0.0% |
| `backbone.blocks.2.1.se.conv_expand.bias` | `bias` | `[288]` | `float32` | `288` | -0.0037 | 0.1582 | -0.4459 | 0.4270 | 2.6813 | 0.0% |
| `backbone.blocks.2.1.conv_pwl.weight` | `weight` | `[48, 288, 1, 1]` | `float32` | `13,824` | 0.0047 | 0.1762 | -1.3036 | 1.4679 | 20.7291 | 0.0% |
| `backbone.blocks.2.1.bn3.weight` | `weight` | `[48]` | `float32` | `48` | 4.0463 | 2.2235 | 1.4461 | 11.5441 | 31.9099 | 0.0% |
| `backbone.blocks.2.1.bn3.bias` | `bias` | `[48]` | `float32` | `48` | 0.8290 | 2.1714 | -2.8985 | 7.5554 | 15.9558 | 0.0% |
| `backbone.blocks.2.1.bn3.running_mean` | `running_mean` | `[48]` | `float32` | `48` | -0.0267 | 0.6832 | -1.8149 | 1.3874 | 4.6876 | 0.0% |
| `backbone.blocks.2.1.bn3.running_var` | `running_var` | `[48]` | `float32` | `48` | 1.0618 | 0.3370 | 0.5301 | 2.0283 | 7.7110 | 0.0% |
| `backbone.blocks.2.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.2.conv_pw.weight` | `weight` | `[288, 48, 1, 1]` | `float32` | `13,824` | -0.0089 | 0.1715 | -1.0256 | 0.9119 | 20.1929 | 0.0% |
| `backbone.blocks.2.2.bn1.weight` | `weight` | `[288]` | `float32` | `288` | 1.0451 | 0.8100 | -1.5464 | 4.5515 | 22.4246 | 0.0% |
| `backbone.blocks.2.2.bn1.bias` | `bias` | `[288]` | `float32` | `288` | 0.1140 | 1.2766 | -4.4963 | 4.3785 | 21.7130 | 0.0% |
| `backbone.blocks.2.2.bn1.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -1.6468 | 2.7883 | -8.8656 | 6.9354 | 54.8851 | 0.0% |
| `backbone.blocks.2.2.bn1.running_var` | `running_var` | `[288]` | `float32` | `288` | 242.5401 | 91.6906 | 54.2885 | 587.8418 | 4399.3926 | 0.0% |
| `backbone.blocks.2.2.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.2.conv_dw.weight` | `weight` | `[288, 1, 5, 5]` | `float32` | `7,200` | 0.0089 | 0.1921 | -1.4939 | 1.6493 | 16.3136 | 0.0% |
| `backbone.blocks.2.2.bn2.weight` | `weight` | `[288]` | `float32` | `288` | 1.5068 | 1.0117 | -0.9836 | 9.2864 | 30.7836 | 0.0% |
| `backbone.blocks.2.2.bn2.bias` | `bias` | `[288]` | `float32` | `288` | -0.7149 | 1.1386 | -8.7717 | 1.7764 | 22.7874 | 0.0% |
| `backbone.blocks.2.2.bn2.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -0.0660 | 1.2372 | -7.1343 | 5.7310 | 20.9889 | 0.0% |
| `backbone.blocks.2.2.bn2.running_var` | `running_var` | `[288]` | `float32` | `288` | 0.9317 | 2.1702 | 0.0032 | 19.5554 | 40.0208 | 0.0% |
| `backbone.blocks.2.2.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.2.2.se.conv_reduce.weight` | `weight` | `[12, 288, 1, 1]` | `float32` | `3,456` | -0.0035 | 0.1677 | -1.3106 | 1.1473 | 9.8592 | 0.0% |
| `backbone.blocks.2.2.se.conv_reduce.bias` | `bias` | `[12]` | `float32` | `12` | 0.0828 | 0.0710 | -0.0495 | 0.2148 | 0.3710 | 0.0% |
| `backbone.blocks.2.2.se.conv_expand.weight` | `weight` | `[288, 12, 1, 1]` | `float32` | `3,456` | 0.0098 | 0.1817 | -1.1319 | 1.3177 | 10.6963 | 0.0% |
| `backbone.blocks.2.2.se.conv_expand.bias` | `bias` | `[288]` | `float32` | `288` | -0.0256 | 0.1759 | -0.6206 | 0.5713 | 3.0112 | 0.0% |
| `backbone.blocks.2.2.conv_pwl.weight` | `weight` | `[48, 288, 1, 1]` | `float32` | `13,824` | 0.0038 | 0.1651 | -1.1904 | 1.3874 | 19.4192 | 0.0% |
| `backbone.blocks.2.2.bn3.weight` | `weight` | `[48]` | `float32` | `48` | 3.2730 | 1.4543 | 1.3500 | 7.2102 | 24.7714 | 0.0% |
| `backbone.blocks.2.2.bn3.bias` | `bias` | `[48]` | `float32` | `48` | 0.6256 | 1.4048 | -2.0249 | 4.8500 | 10.5612 | 0.0% |
| `backbone.blocks.2.2.bn3.running_mean` | `running_mean` | `[48]` | `float32` | `48` | 0.0419 | 0.5637 | -1.0069 | 1.9554 | 3.8754 | 0.0% |
| `backbone.blocks.2.2.bn3.running_var` | `running_var` | `[48]` | `float32` | `48` | 0.7387 | 0.2106 | 0.4863 | 1.3934 | 5.3180 | 0.0% |
| `backbone.blocks.2.2.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.0.conv_pw.weight` | `weight` | `[288, 48, 1, 1]` | `float32` | `13,824` | -0.0139 | 0.2406 | -2.2219 | 2.3447 | 28.3300 | 0.0% |
| `backbone.blocks.3.0.bn1.weight` | `weight` | `[288]` | `float32` | `288` | 1.0037 | 0.6400 | 0.1120 | 4.3345 | 20.1917 | 0.0% |
| `backbone.blocks.3.0.bn1.bias` | `bias` | `[288]` | `float32` | `288` | -0.4053 | 1.2304 | -5.4441 | 8.8612 | 21.9496 | 0.0% |
| `backbone.blocks.3.0.bn1.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -2.6942 | 4.2035 | -15.6839 | 13.8508 | 84.6266 | 0.0% |
| `backbone.blocks.3.0.bn1.running_var` | `running_var` | `[288]` | `float32` | `288` | 552.5082 | 270.6472 | 59.0463 | 2013.7629 | 10437.3916 | 0.0% |
| `backbone.blocks.3.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.0.conv_dw.weight` | `weight` | `[288, 1, 3, 3]` | `float32` | `2,592` | 0.0353 | 0.2338 | -0.6605 | 0.7245 | 12.0351 | 0.0% |
| `backbone.blocks.3.0.bn2.weight` | `weight` | `[288]` | `float32` | `288` | 1.1496 | 0.5928 | -2.8106 | 4.3394 | 21.9426 | 0.0% |
| `backbone.blocks.3.0.bn2.bias` | `bias` | `[288]` | `float32` | `288` | 2.0275 | 2.2937 | -5.1750 | 9.5972 | 51.9026 | 0.0% |
| `backbone.blocks.3.0.bn2.running_mean` | `running_mean` | `[288]` | `float32` | `288` | -0.6330 | 2.1745 | -32.9573 | 1.0493 | 38.3734 | 0.0% |
| `backbone.blocks.3.0.bn2.running_var` | `running_var` | `[288]` | `float32` | `288` | 0.8425 | 2.6349 | 0.0012 | 31.2634 | 46.8709 | 0.0% |
| `backbone.blocks.3.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.0.se.conv_reduce.weight` | `weight` | `[12, 288, 1, 1]` | `float32` | `3,456` | -0.0151 | 0.0745 | -0.4113 | 0.3140 | 4.4654 | 0.0% |
| `backbone.blocks.3.0.se.conv_reduce.bias` | `bias` | `[12]` | `float32` | `12` | -0.0061 | 0.0126 | -0.0246 | 0.0115 | 0.0467 | 0.0% |
| `backbone.blocks.3.0.se.conv_expand.weight` | `weight` | `[288, 12, 1, 1]` | `float32` | `3,456` | -0.0126 | 0.0907 | -0.6163 | 0.3397 | 5.3831 | 0.0% |
| `backbone.blocks.3.0.se.conv_expand.bias` | `bias` | `[288]` | `float32` | `288` | 0.0096 | 0.2597 | -0.5590 | 0.8075 | 4.4029 | 0.0% |
| `backbone.blocks.3.0.conv_pwl.weight` | `weight` | `[88, 288, 1, 1]` | `float32` | `25,344` | -0.0006 | 0.2117 | -1.8670 | 1.8121 | 33.7027 | 0.0% |
| `backbone.blocks.3.0.bn3.weight` | `weight` | `[88]` | `float32` | `88` | 8.2722 | 2.0568 | 4.6395 | 15.6917 | 79.9359 | 0.0% |
| `backbone.blocks.3.0.bn3.bias` | `bias` | `[88]` | `float32` | `88` | -0.0115 | 0.1705 | -0.4533 | 0.6821 | 1.5941 | 0.0% |
| `backbone.blocks.3.0.bn3.running_mean` | `running_mean` | `[88]` | `float32` | `88` | -0.4541 | 5.3829 | -16.6240 | 12.5227 | 50.3892 | 0.0% |
| `backbone.blocks.3.0.bn3.running_var` | `running_var` | `[88]` | `float32` | `88` | 6.2775 | 7.8344 | 1.4544 | 51.6601 | 93.8496 | 0.0% |
| `backbone.blocks.3.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.1.conv_pw.weight` | `weight` | `[528, 88, 1, 1]` | `float32` | `46,464` | 0.0023 | 0.1324 | -1.1102 | 1.1200 | 28.5424 | 0.0% |
| `backbone.blocks.3.1.bn1.weight` | `weight` | `[528]` | `float32` | `528` | 0.9112 | 0.6335 | -0.5506 | 3.3962 | 25.4940 | 0.0% |
| `backbone.blocks.3.1.bn1.bias` | `bias` | `[528]` | `float32` | `528` | 0.3060 | 1.2136 | -6.3565 | 3.1897 | 28.7343 | 0.0% |
| `backbone.blocks.3.1.bn1.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.0460 | 0.2944 | -0.8695 | 0.8479 | 6.8413 | 0.0% |
| `backbone.blocks.3.1.bn1.running_var` | `running_var` | `[528]` | `float32` | `528` | 185.1283 | 76.2008 | 68.1256 | 643.4471 | 4599.5571 | 0.0% |
| `backbone.blocks.3.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.1.conv_dw.weight` | `weight` | `[528, 1, 3, 3]` | `float32` | `4,752` | 0.0150 | 0.2011 | -1.2372 | 1.0895 | 13.8987 | 0.0% |
| `backbone.blocks.3.1.bn2.weight` | `weight` | `[528]` | `float32` | `528` | 1.3806 | 0.5765 | -1.0825 | 4.4701 | 34.3739 | 0.0% |
| `backbone.blocks.3.1.bn2.bias` | `bias` | `[528]` | `float32` | `528` | -0.7711 | 1.0003 | -4.7456 | 1.1888 | 29.0048 | 0.0% |
| `backbone.blocks.3.1.bn2.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.0210 | 0.5730 | -2.5359 | 2.6384 | 13.1621 | 0.0% |
| `backbone.blocks.3.1.bn2.running_var` | `running_var` | `[528]` | `float32` | `528` | 0.2595 | 0.4592 | 0.0005 | 3.4048 | 12.1122 | 0.0% |
| `backbone.blocks.3.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.1.se.conv_reduce.weight` | `weight` | `[22, 528, 1, 1]` | `float32` | `11,616` | 0.0049 | 0.1376 | -1.0523 | 0.9795 | 14.8422 | 0.0% |
| `backbone.blocks.3.1.se.conv_reduce.bias` | `bias` | `[22]` | `float32` | `22` | 0.0775 | 0.0343 | -0.0057 | 0.1432 | 0.3961 | 0.0% |
| `backbone.blocks.3.1.se.conv_expand.weight` | `weight` | `[528, 22, 1, 1]` | `float32` | `11,616` | -0.0078 | 0.1504 | -1.2621 | 1.2269 | 16.2277 | 0.0% |
| `backbone.blocks.3.1.se.conv_expand.bias` | `bias` | `[528]` | `float32` | `528` | -0.0014 | 0.0660 | -0.1706 | 0.2473 | 1.5153 | 0.0% |
| `backbone.blocks.3.1.conv_pwl.weight` | `weight` | `[88, 528, 1, 1]` | `float32` | `46,464` | -0.0006 | 0.1307 | -0.8786 | 0.8964 | 28.1791 | 0.0% |
| `backbone.blocks.3.1.bn3.weight` | `weight` | `[88]` | `float32` | `88` | 2.8169 | 1.3832 | 1.2275 | 7.2465 | 29.4059 | 0.0% |
| `backbone.blocks.3.1.bn3.bias` | `bias` | `[88]` | `float32` | `88` | -0.1717 | 1.1344 | -3.4746 | 3.5362 | 10.7025 | 0.0% |
| `backbone.blocks.3.1.bn3.running_mean` | `running_mean` | `[88]` | `float32` | `88` | 0.0496 | 0.5721 | -1.7147 | 1.7374 | 5.3565 | 0.0% |
| `backbone.blocks.3.1.bn3.running_var` | `running_var` | `[88]` | `float32` | `88` | 0.8057 | 0.1972 | 0.4508 | 1.4668 | 7.7790 | 0.0% |
| `backbone.blocks.3.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.2.conv_pw.weight` | `weight` | `[528, 88, 1, 1]` | `float32` | `46,464` | 0.0021 | 0.1323 | -0.8692 | 0.9378 | 28.5149 | 0.0% |
| `backbone.blocks.3.2.bn1.weight` | `weight` | `[528]` | `float32` | `528` | 0.9292 | 0.6552 | -0.9173 | 6.3186 | 26.1168 | 0.0% |
| `backbone.blocks.3.2.bn1.bias` | `bias` | `[528]` | `float32` | `528` | 0.0326 | 1.3864 | -4.4385 | 3.3697 | 31.8352 | 0.0% |
| `backbone.blocks.3.2.bn1.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.7780 | 1.4594 | -4.5609 | 4.3737 | 37.9737 | 0.0% |
| `backbone.blocks.3.2.bn1.running_var` | `running_var` | `[528]` | `float32` | `528` | 215.4369 | 91.0693 | 67.2437 | 631.0271 | 5373.7168 | 0.0% |
| `backbone.blocks.3.2.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.2.conv_dw.weight` | `weight` | `[528, 1, 3, 3]` | `float32` | `4,752` | 0.0144 | 0.1986 | -1.1872 | 0.9223 | 13.7250 | 0.0% |
| `backbone.blocks.3.2.bn2.weight` | `weight` | `[528]` | `float32` | `528` | 1.2416 | 0.7971 | -2.9315 | 4.8733 | 33.8935 | 0.0% |
| `backbone.blocks.3.2.bn2.bias` | `bias` | `[528]` | `float32` | `528` | -0.7881 | 1.0564 | -5.6190 | 1.1760 | 30.2652 | 0.0% |
| `backbone.blocks.3.2.bn2.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.0762 | 0.6251 | -3.3788 | 2.1721 | 14.4555 | 0.0% |
| `backbone.blocks.3.2.bn2.running_var` | `running_var` | `[528]` | `float32` | `528` | 0.2340 | 0.5680 | 0.0012 | 8.9158 | 14.1052 | 0.0% |
| `backbone.blocks.3.2.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.2.se.conv_reduce.weight` | `weight` | `[22, 528, 1, 1]` | `float32` | `11,616` | 0.0035 | 0.1369 | -1.5440 | 1.3992 | 14.7536 | 0.0% |
| `backbone.blocks.3.2.se.conv_reduce.bias` | `bias` | `[22]` | `float32` | `22` | 0.1091 | 0.0554 | 0.0264 | 0.2231 | 0.5711 | 0.0% |
| `backbone.blocks.3.2.se.conv_expand.weight` | `weight` | `[528, 22, 1, 1]` | `float32` | `11,616` | -0.0054 | 0.1474 | -1.1867 | 1.2677 | 15.8942 | 0.0% |
| `backbone.blocks.3.2.se.conv_expand.bias` | `bias` | `[528]` | `float32` | `528` | -0.0021 | 0.0689 | -0.2230 | 0.2240 | 1.5815 | 0.0% |
| `backbone.blocks.3.2.conv_pwl.weight` | `weight` | `[88, 528, 1, 1]` | `float32` | `46,464` | -0.0007 | 0.1261 | -1.0440 | 0.7590 | 27.1848 | 0.0% |
| `backbone.blocks.3.2.bn3.weight` | `weight` | `[88]` | `float32` | `88` | 2.5738 | 1.0569 | 1.0123 | 5.5562 | 26.0797 | 0.0% |
| `backbone.blocks.3.2.bn3.bias` | `bias` | `[88]` | `float32` | `88` | -0.1670 | 0.9867 | -4.0514 | 2.5277 | 9.3360 | 0.0% |
| `backbone.blocks.3.2.bn3.running_mean` | `running_mean` | `[88]` | `float32` | `88` | 0.0023 | 0.4256 | -0.9979 | 1.0174 | 3.9701 | 0.0% |
| `backbone.blocks.3.2.bn3.running_var` | `running_var` | `[88]` | `float32` | `88` | 0.4249 | 0.0951 | 0.3007 | 0.7600 | 4.0833 | 0.0% |
| `backbone.blocks.3.2.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.3.conv_pw.weight` | `weight` | `[528, 88, 1, 1]` | `float32` | `46,464` | 0.0024 | 0.1329 | -0.7428 | 0.9033 | 28.6455 | 0.0% |
| `backbone.blocks.3.3.bn1.weight` | `weight` | `[528]` | `float32` | `528` | 0.9195 | 0.6263 | -0.6621 | 3.1097 | 25.5554 | 0.0% |
| `backbone.blocks.3.3.bn1.bias` | `bias` | `[528]` | `float32` | `528` | -0.0659 | 1.3873 | -5.1889 | 3.9783 | 31.8832 | 0.0% |
| `backbone.blocks.3.3.bn1.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -1.4878 | 2.5707 | -10.2768 | 6.0815 | 68.2019 | 0.0% |
| `backbone.blocks.3.3.bn1.running_var` | `running_var` | `[528]` | `float32` | `528` | 208.5926 | 71.4689 | 81.5476 | 639.0602 | 5066.1187 | 0.0% |
| `backbone.blocks.3.3.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.3.conv_dw.weight` | `weight` | `[528, 1, 3, 3]` | `float32` | `4,752` | 0.0250 | 0.1913 | -0.9310 | 0.9128 | 13.2978 | 0.0% |
| `backbone.blocks.3.3.bn2.weight` | `weight` | `[528]` | `float32` | `528` | 1.4375 | 0.6952 | -0.2992 | 5.0356 | 36.6839 | 0.0% |
| `backbone.blocks.3.3.bn2.bias` | `bias` | `[528]` | `float32` | `528` | -0.8231 | 1.1629 | -5.6068 | 1.3242 | 32.7162 | 0.0% |
| `backbone.blocks.3.3.bn2.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.0352 | 0.5215 | -5.0572 | 2.4219 | 11.9999 | 0.0% |
| `backbone.blocks.3.3.bn2.running_var` | `running_var` | `[528]` | `float32` | `528` | 0.1740 | 0.3075 | 0.0005 | 2.4465 | 8.1134 | 0.0% |
| `backbone.blocks.3.3.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.3.3.se.conv_reduce.weight` | `weight` | `[22, 528, 1, 1]` | `float32` | `11,616` | 0.0029 | 0.1443 | -1.4465 | 1.1066 | 15.5527 | 0.0% |
| `backbone.blocks.3.3.se.conv_reduce.bias` | `bias` | `[22]` | `float32` | `22` | 0.0619 | 0.0421 | -0.0188 | 0.1437 | 0.3485 | 0.0% |
| `backbone.blocks.3.3.se.conv_expand.weight` | `weight` | `[528, 22, 1, 1]` | `float32` | `11,616` | -0.0102 | 0.1538 | -1.2984 | 1.4861 | 16.6128 | 0.0% |
| `backbone.blocks.3.3.se.conv_expand.bias` | `bias` | `[528]` | `float32` | `528` | -0.0087 | 0.0720 | -0.2407 | 0.2059 | 1.6647 | 0.0% |
| `backbone.blocks.3.3.conv_pwl.weight` | `weight` | `[88, 528, 1, 1]` | `float32` | `46,464` | -0.0009 | 0.1255 | -0.8197 | 0.8287 | 27.0482 | 0.0% |
| `backbone.blocks.3.3.bn3.weight` | `weight` | `[88]` | `float32` | `88` | 2.6015 | 1.0562 | 1.2979 | 5.6373 | 26.3181 | 0.0% |
| `backbone.blocks.3.3.bn3.bias` | `bias` | `[88]` | `float32` | `88` | -0.1149 | 0.8266 | -3.0882 | 2.0969 | 7.7852 | 0.0% |
| `backbone.blocks.3.3.bn3.running_mean` | `running_mean` | `[88]` | `float32` | `88` | 0.0088 | 0.4378 | -1.4027 | 1.0011 | 4.0847 | 0.0% |
| `backbone.blocks.3.3.bn3.running_var` | `running_var` | `[88]` | `float32` | `88` | 0.6574 | 0.1247 | 0.4513 | 0.9999 | 6.2757 | 0.0% |
| `backbone.blocks.3.3.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.0.conv_pw.weight` | `weight` | `[528, 88, 1, 1]` | `float32` | `46,464` | 0.0014 | 0.1775 | -1.3693 | 1.4047 | 38.2563 | 0.0% |
| `backbone.blocks.4.0.bn1.weight` | `weight` | `[528]` | `float32` | `528` | 0.9060 | 0.7294 | -0.1693 | 6.2388 | 26.7157 | 0.0% |
| `backbone.blocks.4.0.bn1.bias` | `bias` | `[528]` | `float32` | `528` | 0.1713 | 1.1788 | -3.9009 | 9.0025 | 27.3465 | 0.0% |
| `backbone.blocks.4.0.bn1.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -2.4471 | 3.5906 | -17.5148 | 9.4934 | 99.7807 | 0.0% |
| `backbone.blocks.4.0.bn1.running_var` | `running_var` | `[528]` | `float32` | `528` | 395.9939 | 182.3379 | 121.1272 | 1529.0184 | 10015.8652 | 0.0% |
| `backbone.blocks.4.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.0.conv_dw.weight` | `weight` | `[528, 1, 5, 5]` | `float32` | `13,200` | -0.0002 | 0.2409 | -1.7404 | 2.1755 | 27.6813 | 0.0% |
| `backbone.blocks.4.0.bn2.weight` | `weight` | `[528]` | `float32` | `528` | 1.8082 | 0.8629 | -2.8128 | 6.3682 | 46.0302 | 0.0% |
| `backbone.blocks.4.0.bn2.bias` | `bias` | `[528]` | `float32` | `528` | 1.0598 | 2.2621 | -5.5183 | 8.9521 | 57.3564 | 0.0% |
| `backbone.blocks.4.0.bn2.running_mean` | `running_mean` | `[528]` | `float32` | `528` | -0.5447 | 2.3548 | -41.1776 | 5.8074 | 55.4887 | 0.0% |
| `backbone.blocks.4.0.bn2.running_var` | `running_var` | `[528]` | `float32` | `528` | 1.2362 | 3.8356 | 0.0025 | 70.0857 | 92.5209 | 0.0% |
| `backbone.blocks.4.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.0.se.conv_reduce.weight` | `weight` | `[22, 528, 1, 1]` | `float32` | `11,616` | -0.0144 | 0.0683 | -0.4553 | 0.4985 | 7.5261 | 0.0% |
| `backbone.blocks.4.0.se.conv_reduce.bias` | `bias` | `[22]` | `float32` | `22` | -0.0096 | 0.0123 | -0.0508 | 0.0081 | 0.0722 | 0.0% |
| `backbone.blocks.4.0.se.conv_expand.weight` | `weight` | `[528, 22, 1, 1]` | `float32` | `11,616` | -0.0166 | 0.0885 | -0.5378 | 0.6227 | 9.7080 | 0.0% |
| `backbone.blocks.4.0.se.conv_expand.bias` | `bias` | `[528]` | `float32` | `528` | -0.0083 | 0.1784 | -0.6781 | 0.6564 | 4.1002 | 0.0% |
| `backbone.blocks.4.0.conv_pwl.weight` | `weight` | `[120, 528, 1, 1]` | `float32` | `63,360` | 0.0008 | 0.1663 | -1.2349 | 1.1865 | 41.8593 | 0.0% |
| `backbone.blocks.4.0.bn3.weight` | `weight` | `[120]` | `float32` | `120` | 8.0057 | 1.2576 | 5.8996 | 12.1958 | 88.7647 | 0.0% |
| `backbone.blocks.4.0.bn3.bias` | `bias` | `[120]` | `float32` | `120` | 0.0142 | 0.1746 | -0.4296 | 0.8554 | 1.9115 | 0.0% |
| `backbone.blocks.4.0.bn3.running_mean` | `running_mean` | `[120]` | `float32` | `120` | 0.2480 | 5.0426 | -13.6598 | 14.0627 | 55.0751 | 0.0% |
| `backbone.blocks.4.0.bn3.running_var` | `running_var` | `[120]` | `float32` | `120` | 18.3875 | 13.4302 | 7.6332 | 77.2805 | 249.0702 | 0.0% |
| `backbone.blocks.4.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.1.conv_pw.weight` | `weight` | `[720, 120, 1, 1]` | `float32` | `86,400` | -0.0004 | 0.1283 | -0.7116 | 0.6438 | 37.7008 | 0.0% |
| `backbone.blocks.4.1.bn1.weight` | `weight` | `[720]` | `float32` | `720` | 1.0031 | 0.6240 | -1.8320 | 3.1588 | 31.6934 | 0.0% |
| `backbone.blocks.4.1.bn1.bias` | `bias` | `[720]` | `float32` | `720` | -0.4759 | 1.0713 | -4.8916 | 3.0568 | 31.4369 | 0.0% |
| `backbone.blocks.4.1.bn1.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -0.2100 | 0.3049 | -1.2031 | 1.1152 | 9.9292 | 0.0% |
| `backbone.blocks.4.1.bn1.running_var` | `running_var` | `[720]` | `float32` | `720` | 213.9699 | 60.6042 | 84.5775 | 524.6485 | 5966.9629 | 0.0% |
| `backbone.blocks.4.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.1.conv_dw.weight` | `weight` | `[720, 1, 5, 5]` | `float32` | `18,000` | 0.0188 | 0.1452 | -1.1271 | 1.1977 | 19.6492 | 0.0% |
| `backbone.blocks.4.1.bn2.weight` | `weight` | `[720]` | `float32` | `720` | 1.4378 | 0.5979 | 0.3505 | 3.7720 | 41.7797 | 0.0% |
| `backbone.blocks.4.1.bn2.bias` | `bias` | `[720]` | `float32` | `720` | -0.8202 | 1.1431 | -6.0657 | 0.9486 | 37.7349 | 0.0% |
| `backbone.blocks.4.1.bn2.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -0.0182 | 0.5402 | -4.8529 | 2.6830 | 14.4939 | 0.0% |
| `backbone.blocks.4.1.bn2.running_var` | `running_var` | `[720]` | `float32` | `720` | 0.3548 | 0.7161 | 0.0017 | 4.8836 | 21.4314 | 0.0% |
| `backbone.blocks.4.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.1.se.conv_reduce.weight` | `weight` | `[30, 720, 1, 1]` | `float32` | `21,600` | -0.0002 | 0.1325 | -1.3215 | 1.2790 | 19.4708 | 0.0% |
| `backbone.blocks.4.1.se.conv_reduce.bias` | `bias` | `[30]` | `float32` | `30` | 0.0569 | 0.0269 | -0.0028 | 0.1329 | 0.3435 | 0.0% |
| `backbone.blocks.4.1.se.conv_expand.weight` | `weight` | `[720, 30, 1, 1]` | `float32` | `21,600` | -0.0042 | 0.1416 | -1.3356 | 1.8268 | 20.8156 | 0.0% |
| `backbone.blocks.4.1.se.conv_expand.bias` | `bias` | `[720]` | `float32` | `720` | 0.0053 | 0.0729 | -0.2249 | 0.2333 | 1.9597 | 0.0% |
| `backbone.blocks.4.1.conv_pwl.weight` | `weight` | `[120, 720, 1, 1]` | `float32` | `86,400` | -0.0002 | 0.1232 | -0.7496 | 0.7755 | 36.2210 | 0.0% |
| `backbone.blocks.4.1.bn3.weight` | `weight` | `[120]` | `float32` | `120` | 2.7773 | 1.3022 | 0.9376 | 8.1241 | 33.5772 | 0.0% |
| `backbone.blocks.4.1.bn3.bias` | `bias` | `[120]` | `float32` | `120` | 0.0214 | 0.8335 | -3.1246 | 2.3583 | 9.0950 | 0.0% |
| `backbone.blocks.4.1.bn3.running_mean` | `running_mean` | `[120]` | `float32` | `120` | -0.0117 | 0.4835 | -1.6159 | 1.0841 | 5.2761 | 0.0% |
| `backbone.blocks.4.1.bn3.running_var` | `running_var` | `[120]` | `float32` | `120` | 1.3104 | 0.2860 | 0.8535 | 2.6736 | 14.6894 | 0.0% |
| `backbone.blocks.4.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.2.conv_pw.weight` | `weight` | `[720, 120, 1, 1]` | `float32` | `86,400` | -0.0004 | 0.1271 | -0.7285 | 0.6410 | 37.3489 | 0.0% |
| `backbone.blocks.4.2.bn1.weight` | `weight` | `[720]` | `float32` | `720` | 1.0608 | 0.5237 | -0.8578 | 2.8514 | 31.7395 | 0.0% |
| `backbone.blocks.4.2.bn1.bias` | `bias` | `[720]` | `float32` | `720` | -0.6907 | 1.0247 | -4.4608 | 2.9530 | 33.1437 | 0.0% |
| `backbone.blocks.4.2.bn1.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -1.7406 | 1.3500 | -5.8820 | 2.8550 | 59.0926 | 0.0% |
| `backbone.blocks.4.2.bn1.running_var` | `running_var` | `[720]` | `float32` | `720` | 226.5088 | 60.8754 | 109.4346 | 564.3843 | 6293.2495 | 0.0% |
| `backbone.blocks.4.2.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.2.conv_dw.weight` | `weight` | `[720, 1, 5, 5]` | `float32` | `18,000` | 0.0217 | 0.1414 | -1.1073 | 1.2518 | 19.1914 | 0.0% |
| `backbone.blocks.4.2.bn2.weight` | `weight` | `[720]` | `float32` | `720` | 1.5135 | 0.5897 | 0.4040 | 4.3176 | 43.5810 | 0.0% |
| `backbone.blocks.4.2.bn2.bias` | `bias` | `[720]` | `float32` | `720` | -0.9831 | 1.2292 | -5.8746 | 0.9994 | 42.2160 | 0.0% |
| `backbone.blocks.4.2.bn2.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -0.0258 | 0.4809 | -4.8868 | 3.1859 | 12.9136 | 0.0% |
| `backbone.blocks.4.2.bn2.running_var` | `running_var` | `[720]` | `float32` | `720` | 0.2701 | 0.5445 | 0.0021 | 4.4333 | 16.3012 | 0.0% |
| `backbone.blocks.4.2.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.2.se.conv_reduce.weight` | `weight` | `[30, 720, 1, 1]` | `float32` | `21,600` | -0.0026 | 0.1334 | -1.0594 | 1.0553 | 19.6040 | 0.0% |
| `backbone.blocks.4.2.se.conv_reduce.bias` | `bias` | `[30]` | `float32` | `30` | 0.0565 | 0.0227 | 0.0087 | 0.1017 | 0.3326 | 0.0% |
| `backbone.blocks.4.2.se.conv_expand.weight` | `weight` | `[720, 30, 1, 1]` | `float32` | `21,600` | -0.0082 | 0.1411 | -1.2095 | 1.1091 | 20.7672 | 0.0% |
| `backbone.blocks.4.2.se.conv_expand.bias` | `bias` | `[720]` | `float32` | `720` | -0.0017 | 0.0682 | -0.2358 | 0.2309 | 1.8294 | 0.0% |
| `backbone.blocks.4.2.conv_pwl.weight` | `weight` | `[120, 720, 1, 1]` | `float32` | `86,400` | 0.0003 | 0.1218 | -0.7041 | 0.7370 | 35.7909 | 0.0% |
| `backbone.blocks.4.2.bn3.weight` | `weight` | `[120]` | `float32` | `120` | 2.7379 | 1.2951 | 0.8960 | 7.5505 | 33.1529 | 0.0% |
| `backbone.blocks.4.2.bn3.bias` | `bias` | `[120]` | `float32` | `120` | 0.0743 | 0.7498 | -2.9618 | 2.0140 | 8.2193 | 0.0% |
| `backbone.blocks.4.2.bn3.running_mean` | `running_mean` | `[120]` | `float32` | `120` | 0.0010 | 0.4616 | -1.3758 | 0.9391 | 5.0360 | 0.0% |
| `backbone.blocks.4.2.bn3.running_var` | `running_var` | `[120]` | `float32` | `120` | 1.2719 | 0.2999 | 0.9389 | 3.1007 | 14.3123 | 0.0% |
| `backbone.blocks.4.2.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.3.conv_pw.weight` | `weight` | `[720, 120, 1, 1]` | `float32` | `86,400` | -0.0007 | 0.1273 | -0.8950 | 0.6893 | 37.4213 | 0.0% |
| `backbone.blocks.4.3.bn1.weight` | `weight` | `[720]` | `float32` | `720` | 1.0540 | 0.5205 | -0.1853 | 3.3003 | 31.5384 | 0.0% |
| `backbone.blocks.4.3.bn1.bias` | `bias` | `[720]` | `float32` | `720` | -0.7961 | 1.0790 | -4.8505 | 2.8434 | 35.9631 | 0.0% |
| `backbone.blocks.4.3.bn1.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -3.1182 | 2.4830 | -9.5946 | 13.7454 | 106.9260 | 0.0% |
| `backbone.blocks.4.3.bn1.running_var` | `running_var` | `[720]` | `float32` | `720` | 267.3542 | 79.5389 | 101.6382 | 710.4684 | 7484.1875 | 0.0% |
| `backbone.blocks.4.3.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.3.conv_dw.weight` | `weight` | `[720, 1, 5, 5]` | `float32` | `18,000` | 0.0195 | 0.1417 | -1.1674 | 1.2494 | 19.1928 | 0.0% |
| `backbone.blocks.4.3.bn2.weight` | `weight` | `[720]` | `float32` | `720` | 1.4102 | 0.6080 | 0.2572 | 6.3722 | 41.2029 | 0.0% |
| `backbone.blocks.4.3.bn2.bias` | `bias` | `[720]` | `float32` | `720` | -0.9987 | 1.2999 | -5.9465 | 1.0712 | 43.9667 | 0.0% |
| `backbone.blocks.4.3.bn2.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -0.0342 | 0.3974 | -3.1046 | 2.4406 | 10.6962 | 0.0% |
| `backbone.blocks.4.3.bn2.running_var` | `running_var` | `[720]` | `float32` | `720` | 0.2608 | 0.6269 | 0.0023 | 5.9425 | 18.2082 | 0.0% |
| `backbone.blocks.4.3.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.4.3.se.conv_reduce.weight` | `weight` | `[30, 720, 1, 1]` | `float32` | `21,600` | -0.0028 | 0.1273 | -0.8381 | 1.0680 | 18.7067 | 0.0% |
| `backbone.blocks.4.3.se.conv_reduce.bias` | `bias` | `[30]` | `float32` | `30` | 0.0629 | 0.0305 | 0.0061 | 0.1616 | 0.3817 | 0.0% |
| `backbone.blocks.4.3.se.conv_expand.weight` | `weight` | `[720, 30, 1, 1]` | `float32` | `21,600` | -0.0155 | 0.1367 | -1.2137 | 1.2526 | 20.2159 | 0.0% |
| `backbone.blocks.4.3.se.conv_expand.bias` | `bias` | `[720]` | `float32` | `720` | -0.0123 | 0.0758 | -0.2803 | 0.3499 | 2.0598 | 0.0% |
| `backbone.blocks.4.3.conv_pwl.weight` | `weight` | `[120, 720, 1, 1]` | `float32` | `86,400` | 0.0009 | 0.1210 | -0.7360 | 0.8121 | 35.5573 | 0.0% |
| `backbone.blocks.4.3.bn3.weight` | `weight` | `[120]` | `float32` | `120` | 2.7653 | 1.1476 | 1.0856 | 6.5582 | 32.7774 | 0.0% |
| `backbone.blocks.4.3.bn3.bias` | `bias` | `[120]` | `float32` | `120` | 0.0269 | 0.4732 | -2.1493 | 1.0801 | 5.1708 | 0.0% |
| `backbone.blocks.4.3.bn3.running_mean` | `running_mean` | `[120]` | `float32` | `120` | 0.0786 | 0.4568 | -1.3330 | 1.4725 | 5.0569 | 0.0% |
| `backbone.blocks.4.3.bn3.running_var` | `running_var` | `[120]` | `float32` | `120` | 1.0155 | 0.2557 | 0.7008 | 2.2649 | 11.4682 | 0.0% |
| `backbone.blocks.4.3.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.0.conv_pw.weight` | `weight` | `[720, 120, 1, 1]` | `float32` | `86,400` | 0.0019 | 0.1680 | -1.7452 | 1.1643 | 49.3768 | 0.0% |
| `backbone.blocks.5.0.bn1.weight` | `weight` | `[720]` | `float32` | `720` | 0.9622 | 0.4642 | -1.2660 | 5.5128 | 28.6624 | 0.0% |
| `backbone.blocks.5.0.bn1.bias` | `bias` | `[720]` | `float32` | `720` | -1.0341 | 1.1383 | -4.8510 | 8.3801 | 41.2508 | 0.0% |
| `backbone.blocks.5.0.bn1.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -3.5429 | 2.9427 | -14.3198 | 9.2890 | 123.5470 | 0.0% |
| `backbone.blocks.5.0.bn1.running_var` | `running_var` | `[720]` | `float32` | `720` | 529.9443 | 165.2034 | 140.2989 | 1263.0029 | 14893.9121 | 0.0% |
| `backbone.blocks.5.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.0.conv_dw.weight` | `weight` | `[720, 1, 5, 5]` | `float32` | `18,000` | 0.0367 | 0.1578 | -0.8255 | 0.8683 | 21.7347 | 0.0% |
| `backbone.blocks.5.0.bn2.weight` | `weight` | `[720]` | `float32` | `720` | 1.3850 | 0.5427 | 0.8031 | 8.1643 | 39.9118 | 0.0% |
| `backbone.blocks.5.0.bn2.bias` | `bias` | `[720]` | `float32` | `720` | 2.6450 | 2.6383 | -8.7459 | 10.7863 | 100.2097 | 0.0% |
| `backbone.blocks.5.0.bn2.running_mean` | `running_mean` | `[720]` | `float32` | `720` | -0.5938 | 1.5395 | -19.6471 | 7.5105 | 44.2489 | 0.0% |
| `backbone.blocks.5.0.bn2.running_var` | `running_var` | `[720]` | `float32` | `720` | 0.4838 | 2.3198 | 0.0031 | 37.8214 | 63.5435 | 0.0% |
| `backbone.blocks.5.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.0.se.conv_reduce.weight` | `weight` | `[30, 720, 1, 1]` | `float32` | `21,600` | -0.0131 | 0.0236 | -0.1347 | 0.0998 | 3.9590 | 0.0% |
| `backbone.blocks.5.0.se.conv_reduce.bias` | `bias` | `[30]` | `float32` | `30` | -0.0256 | 0.0062 | -0.0405 | -0.0117 | 0.1444 | 0.0% |
| `backbone.blocks.5.0.se.conv_expand.weight` | `weight` | `[720, 30, 1, 1]` | `float32` | `21,600` | 0.0012 | 0.0368 | -0.1568 | 0.1822 | 5.4125 | 0.0% |
| `backbone.blocks.5.0.se.conv_expand.bias` | `bias` | `[720]` | `float32` | `720` | 0.0110 | 0.1328 | -0.7724 | 0.4323 | 3.5736 | 0.0% |
| `backbone.blocks.5.0.conv_pwl.weight` | `weight` | `[208, 720, 1, 1]` | `float32` | `149,760` | 0.0005 | 0.1537 | -1.2871 | 1.1547 | 59.4985 | 0.0% |
| `backbone.blocks.5.0.bn3.weight` | `weight` | `[208]` | `float32` | `208` | 7.1466 | 1.0189 | 5.8064 | 12.2432 | 104.1070 | 0.0% |
| `backbone.blocks.5.0.bn3.bias` | `bias` | `[208]` | `float32` | `208` | -0.0005 | 0.1382 | -0.7196 | 0.4573 | 1.9889 | 0.0% |
| `backbone.blocks.5.0.bn3.running_mean` | `running_mean` | `[208]` | `float32` | `208` | -0.2801 | 8.2758 | -19.5903 | 23.5409 | 119.1369 | 0.0% |
| `backbone.blocks.5.0.bn3.running_var` | `running_var` | `[208]` | `float32` | `208` | 11.7088 | 7.7430 | 5.3910 | 73.3750 | 202.3035 | 0.0% |
| `backbone.blocks.5.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.1.conv_pw.weight` | `weight` | `[1248, 208, 1, 1]` | `float32` | `259,584` | 0.0002 | 0.1110 | -0.9288 | 0.6529 | 56.5778 | 0.0% |
| `backbone.blocks.5.1.bn1.weight` | `weight` | `[1248]` | `float32` | `1,248` | 0.8366 | 0.5330 | -1.3460 | 3.7334 | 35.0406 | 0.0% |
| `backbone.blocks.5.1.bn1.bias` | `bias` | `[1248]` | `float32` | `1,248` | -0.6101 | 1.0007 | -4.6418 | 3.5697 | 41.3909 | 0.0% |
| `backbone.blocks.5.1.bn1.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.2511 | 0.2936 | -1.3761 | 1.1637 | 13.6438 | 0.0% |
| `backbone.blocks.5.1.bn1.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 224.0607 | 78.4507 | 102.4227 | 740.9832 | 8386.1963 | 0.0% |
| `backbone.blocks.5.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.1.conv_dw.weight` | `weight` | `[1248, 1, 5, 5]` | `float32` | `31,200` | 0.0198 | 0.1242 | -0.8848 | 1.0220 | 22.2147 | 0.0% |
| `backbone.blocks.5.1.bn2.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.5386 | 0.5218 | 0.3593 | 3.9662 | 57.3912 | 0.0% |
| `backbone.blocks.5.1.bn2.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.1011 | 1.1665 | -6.0992 | 1.1033 | 56.6581 | 0.0% |
| `backbone.blocks.5.1.bn2.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.0783 | 0.3344 | -5.1171 | 2.7578 | 12.1272 | 0.0% |
| `backbone.blocks.5.1.bn2.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 0.1370 | 0.4275 | 0.0014 | 7.9908 | 15.8511 | 0.0% |
| `backbone.blocks.5.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.1.se.conv_reduce.weight` | `weight` | `[52, 1248, 1, 1]` | `float32` | `64,896` | -0.0032 | 0.1126 | -0.8143 | 1.0950 | 28.6918 | 0.0% |
| `backbone.blocks.5.1.se.conv_reduce.bias` | `bias` | `[52]` | `float32` | `52` | 0.0303 | 0.0420 | -0.0673 | 0.1853 | 0.3715 | 0.0% |
| `backbone.blocks.5.1.se.conv_expand.weight` | `weight` | `[1248, 52, 1, 1]` | `float32` | `64,896` | -0.0115 | 0.1238 | -0.9234 | 1.0693 | 31.6714 | 0.0% |
| `backbone.blocks.5.1.se.conv_expand.bias` | `bias` | `[1248]` | `float32` | `1,248` | 0.0140 | 0.0641 | -0.1684 | 0.2370 | 2.3167 | 0.0% |
| `backbone.blocks.5.1.conv_pwl.weight` | `weight` | `[208, 1248, 1, 1]` | `float32` | `259,584` | -0.0005 | 0.1105 | -0.7471 | 0.9159 | 56.3003 | 0.0% |
| `backbone.blocks.5.1.bn3.weight` | `weight` | `[208]` | `float32` | `208` | 2.5646 | 0.8740 | 1.2918 | 7.1738 | 39.0660 | 0.0% |
| `backbone.blocks.5.1.bn3.bias` | `bias` | `[208]` | `float32` | `208` | -0.0672 | 0.7587 | -3.5980 | 2.6553 | 10.9580 | 0.0% |
| `backbone.blocks.5.1.bn3.running_mean` | `running_mean` | `[208]` | `float32` | `208` | 0.0002 | 0.5545 | -2.2940 | 1.4352 | 7.9784 | 0.0% |
| `backbone.blocks.5.1.bn3.running_var` | `running_var` | `[208]` | `float32` | `208` | 2.4700 | 0.5363 | 1.6771 | 5.3638 | 36.4487 | 0.0% |
| `backbone.blocks.5.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.2.conv_pw.weight` | `weight` | `[1248, 208, 1, 1]` | `float32` | `259,584` | 0.0008 | 0.1106 | -0.7920 | 0.7982 | 56.3281 | 0.0% |
| `backbone.blocks.5.2.bn1.weight` | `weight` | `[1248]` | `float32` | `1,248` | 0.9428 | 0.5000 | -0.2675 | 3.1595 | 37.6990 | 0.0% |
| `backbone.blocks.5.2.bn1.bias` | `bias` | `[1248]` | `float32` | `1,248` | -0.9219 | 1.1757 | -4.6915 | 3.0665 | 52.7687 | 0.0% |
| `backbone.blocks.5.2.bn1.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -1.9731 | 1.6765 | -7.5483 | 5.6706 | 91.4521 | 0.0% |
| `backbone.blocks.5.2.bn1.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 255.8272 | 93.0026 | 110.3452 | 886.4900 | 9615.8438 | 0.0% |
| `backbone.blocks.5.2.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.2.conv_dw.weight` | `weight` | `[1248, 1, 5, 5]` | `float32` | `31,200` | 0.0231 | 0.1185 | -1.0863 | 1.0473 | 21.3224 | 0.0% |
| `backbone.blocks.5.2.bn2.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.5584 | 0.5671 | 0.3198 | 4.3870 | 58.5835 | 0.0% |
| `backbone.blocks.5.2.bn2.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.2440 | 1.3382 | -6.3798 | 1.1468 | 64.5331 | 0.0% |
| `backbone.blocks.5.2.bn2.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.0831 | 0.3041 | -2.9315 | 3.4620 | 11.1311 | 0.0% |
| `backbone.blocks.5.2.bn2.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 0.1118 | 0.3863 | 0.0002 | 6.9569 | 14.2013 | 0.0% |
| `backbone.blocks.5.2.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.2.se.conv_reduce.weight` | `weight` | `[52, 1248, 1, 1]` | `float32` | `64,896` | -0.0047 | 0.1122 | -1.4118 | 1.0931 | 28.6162 | 0.0% |
| `backbone.blocks.5.2.se.conv_reduce.bias` | `bias` | `[52]` | `float32` | `52` | 0.0482 | 0.0552 | -0.0482 | 0.2233 | 0.5254 | 0.0% |
| `backbone.blocks.5.2.se.conv_expand.weight` | `weight` | `[1248, 52, 1, 1]` | `float32` | `64,896` | -0.0158 | 0.1240 | -1.2127 | 1.2627 | 31.8395 | 0.0% |
| `backbone.blocks.5.2.se.conv_expand.bias` | `bias` | `[1248]` | `float32` | `1,248` | 0.0145 | 0.0704 | -0.2991 | 0.3209 | 2.5372 | 0.0% |
| `backbone.blocks.5.2.conv_pwl.weight` | `weight` | `[208, 1248, 1, 1]` | `float32` | `259,584` | -0.0007 | 0.1092 | -0.9208 | 0.6625 | 55.6158 | 0.0% |
| `backbone.blocks.5.2.bn3.weight` | `weight` | `[208]` | `float32` | `208` | 2.5477 | 0.8708 | 1.0376 | 6.8562 | 38.8203 | 0.0% |
| `backbone.blocks.5.2.bn3.bias` | `bias` | `[208]` | `float32` | `208` | -0.0478 | 0.7646 | -3.9165 | 3.1234 | 11.0222 | 0.0% |
| `backbone.blocks.5.2.bn3.running_mean` | `running_mean` | `[208]` | `float32` | `208` | -0.0200 | 0.5482 | -1.5807 | 1.5097 | 7.8920 | 0.0% |
| `backbone.blocks.5.2.bn3.running_var` | `running_var` | `[208]` | `float32` | `208` | 2.4182 | 0.5298 | 1.5674 | 5.3587 | 35.6988 | 0.0% |
| `backbone.blocks.5.2.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.3.conv_pw.weight` | `weight` | `[1248, 208, 1, 1]` | `float32` | `259,584` | 0.0010 | 0.1110 | -0.7149 | 0.8937 | 56.5658 | 0.0% |
| `backbone.blocks.5.3.bn1.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.1015 | 0.5273 | -0.5824 | 3.5569 | 43.1390 | 0.0% |
| `backbone.blocks.5.3.bn1.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.4104 | 1.3128 | -5.4646 | 2.7693 | 68.0542 | 0.0% |
| `backbone.blocks.5.3.bn1.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -4.0515 | 3.1462 | -18.9708 | 9.0763 | 181.1878 | 0.0% |
| `backbone.blocks.5.3.bn1.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 303.0964 | 125.6092 | 143.0389 | 2202.5232 | 11589.8809 | 0.0% |
| `backbone.blocks.5.3.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.3.conv_dw.weight` | `weight` | `[1248, 1, 5, 5]` | `float32` | `31,200` | 0.0297 | 0.1095 | -0.9195 | 1.0377 | 20.0480 | 0.0% |
| `backbone.blocks.5.3.bn2.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.5856 | 0.5778 | 0.3614 | 4.2924 | 59.6136 | 0.0% |
| `backbone.blocks.5.3.bn2.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.3189 | 1.4703 | -5.8886 | 1.1948 | 69.7618 | 0.0% |
| `backbone.blocks.5.3.bn2.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.1152 | 0.2789 | -3.1322 | 2.9569 | 10.6547 | 0.0% |
| `backbone.blocks.5.3.bn2.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 0.0985 | 0.4785 | 0.0014 | 11.0794 | 17.2510 | 0.0% |
| `backbone.blocks.5.3.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.3.se.conv_reduce.weight` | `weight` | `[52, 1248, 1, 1]` | `float32` | `64,896` | -0.0036 | 0.1104 | -0.6747 | 0.9990 | 28.1401 | 0.0% |
| `backbone.blocks.5.3.se.conv_reduce.bias` | `bias` | `[52]` | `float32` | `52` | 0.0464 | 0.0556 | -0.0249 | 0.2419 | 0.5192 | 0.0% |
| `backbone.blocks.5.3.se.conv_expand.weight` | `weight` | `[1248, 52, 1, 1]` | `float32` | `64,896` | -0.0132 | 0.1230 | -0.7689 | 0.7070 | 31.5060 | 0.0% |
| `backbone.blocks.5.3.se.conv_expand.bias` | `bias` | `[1248]` | `float32` | `1,248` | 0.0200 | 0.0705 | -0.2683 | 0.3914 | 2.5873 | 0.0% |
| `backbone.blocks.5.3.conv_pwl.weight` | `weight` | `[208, 1248, 1, 1]` | `float32` | `259,584` | -0.0007 | 0.1080 | -0.8665 | 0.7506 | 55.0418 | 0.0% |
| `backbone.blocks.5.3.bn3.weight` | `weight` | `[208]` | `float32` | `208` | 2.5789 | 0.8094 | 0.9341 | 6.7181 | 38.9745 | 0.0% |
| `backbone.blocks.5.3.bn3.bias` | `bias` | `[208]` | `float32` | `208` | -0.0435 | 0.7322 | -3.7607 | 2.8899 | 10.5534 | 0.0% |
| `backbone.blocks.5.3.bn3.running_mean` | `running_mean` | `[208]` | `float32` | `208` | 0.0133 | 0.6303 | -2.6614 | 1.3496 | 9.0704 | 0.0% |
| `backbone.blocks.5.3.bn3.running_var` | `running_var` | `[208]` | `float32` | `208` | 2.9493 | 0.8006 | 1.9438 | 7.1870 | 44.0672 | 0.0% |
| `backbone.blocks.5.3.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.4.conv_pw.weight` | `weight` | `[1248, 208, 1, 1]` | `float32` | `259,584` | 0.0009 | 0.1109 | -0.7986 | 0.7909 | 56.4845 | 0.0% |
| `backbone.blocks.5.4.bn1.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.2094 | 0.5321 | -0.2827 | 4.1804 | 46.6735 | 0.0% |
| `backbone.blocks.5.4.bn1.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.7434 | 1.3839 | -5.8246 | 2.7724 | 78.6225 | 0.0% |
| `backbone.blocks.5.4.bn1.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -5.9083 | 4.5311 | -19.0625 | 29.7558 | 262.9965 | 0.0% |
| `backbone.blocks.5.4.bn1.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 372.8953 | 167.2627 | 149.5872 | 2207.1138 | 14436.8506 | 0.0% |
| `backbone.blocks.5.4.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.4.conv_dw.weight` | `weight` | `[1248, 1, 5, 5]` | `float32` | `31,200` | 0.0398 | 0.1016 | -1.0355 | 0.7615 | 19.2756 | 0.0% |
| `backbone.blocks.5.4.bn2.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.4521 | 0.5690 | 0.4267 | 5.7139 | 55.0938 | 0.0% |
| `backbone.blocks.5.4.bn2.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.2836 | 1.5624 | -6.6077 | 1.2288 | 71.4166 | 0.0% |
| `backbone.blocks.5.4.bn2.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.1204 | 0.2720 | -2.9042 | 1.8197 | 10.5055 | 0.0% |
| `backbone.blocks.5.4.bn2.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 0.0764 | 0.2987 | 0.0001 | 4.6503 | 10.8871 | 0.0% |
| `backbone.blocks.5.4.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.5.4.se.conv_reduce.weight` | `weight` | `[52, 1248, 1, 1]` | `float32` | `64,896` | -0.0008 | 0.1077 | -0.7293 | 0.8394 | 27.4456 | 0.0% |
| `backbone.blocks.5.4.se.conv_reduce.bias` | `bias` | `[52]` | `float32` | `52` | 0.0578 | 0.0633 | -0.0286 | 0.3022 | 0.6146 | 0.0% |
| `backbone.blocks.5.4.se.conv_expand.weight` | `weight` | `[1248, 52, 1, 1]` | `float32` | `64,896` | -0.0102 | 0.1221 | -0.7535 | 0.8921 | 31.2235 | 0.0% |
| `backbone.blocks.5.4.se.conv_expand.bias` | `bias` | `[1248]` | `float32` | `1,248` | 0.0166 | 0.0872 | -0.8792 | 0.7087 | 3.1328 | 0.0% |
| `backbone.blocks.5.4.conv_pwl.weight` | `weight` | `[208, 1248, 1, 1]` | `float32` | `259,584` | -0.0004 | 0.1069 | -0.6773 | 0.7180 | 54.4757 | 0.0% |
| `backbone.blocks.5.4.bn3.weight` | `weight` | `[208]` | `float32` | `208` | 2.6118 | 0.7279 | 1.1876 | 5.9867 | 39.0963 | 0.0% |
| `backbone.blocks.5.4.bn3.bias` | `bias` | `[208]` | `float32` | `208` | -0.0269 | 0.6213 | -3.8090 | 2.4264 | 8.9473 | 0.0% |
| `backbone.blocks.5.4.bn3.running_mean` | `running_mean` | `[208]` | `float32` | `208` | -0.0461 | 0.5521 | -1.7437 | 1.6439 | 7.9715 | 0.0% |
| `backbone.blocks.5.4.bn3.running_var` | `running_var` | `[208]` | `float32` | `208` | 1.9376 | 0.6739 | 0.9729 | 6.4506 | 29.5788 | 0.0% |
| `backbone.blocks.5.4.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.0.conv_pw.weight` | `weight` | `[1248, 208, 1, 1]` | `float32` | `259,584` | 0.0002 | 0.1399 | -1.2957 | 1.3434 | 71.2766 | 0.0% |
| `backbone.blocks.6.0.bn1.weight` | `weight` | `[1248]` | `float32` | `1,248` | 0.7795 | 0.4218 | -1.2520 | 4.6686 | 31.3077 | 0.0% |
| `backbone.blocks.6.0.bn1.bias` | `bias` | `[1248]` | `float32` | `1,248` | -0.0687 | 1.8238 | -3.1488 | 8.5525 | 64.4498 | 0.0% |
| `backbone.blocks.6.0.bn1.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -6.3963 | 11.2945 | -32.4601 | 44.5322 | 458.4035 | 0.0% |
| `backbone.blocks.6.0.bn1.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 938.6646 | 400.1250 | 227.4914 | 3323.7556 | 36045.0625 | 0.0% |
| `backbone.blocks.6.0.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.0.conv_dw.weight` | `weight` | `[1248, 1, 3, 3]` | `float32` | `11,232` | 0.0511 | 0.1625 | -0.9748 | 1.1793 | 18.0501 | 0.0% |
| `backbone.blocks.6.0.bn2.weight` | `weight` | `[1248]` | `float32` | `1,248` | 1.8365 | 0.6891 | 0.6090 | 5.0653 | 69.2907 | 0.0% |
| `backbone.blocks.6.0.bn2.bias` | `bias` | `[1248]` | `float32` | `1,248` | -1.6598 | 1.9939 | -9.0527 | 1.7885 | 91.6277 | 0.0% |
| `backbone.blocks.6.0.bn2.running_mean` | `running_mean` | `[1248]` | `float32` | `1,248` | -0.7900 | 1.4424 | -7.1768 | 4.1425 | 58.0792 | 0.0% |
| `backbone.blocks.6.0.bn2.running_var` | `running_var` | `[1248]` | `float32` | `1,248` | 0.2294 | 0.6466 | 0.0008 | 13.9259 | 24.2303 | 0.0% |
| `backbone.blocks.6.0.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.0.se.conv_reduce.weight` | `weight` | `[52, 1248, 1, 1]` | `float32` | `64,896` | -0.0105 | 0.1259 | -1.0151 | 1.7302 | 32.1829 | 0.0% |
| `backbone.blocks.6.0.se.conv_reduce.bias` | `bias` | `[52]` | `float32` | `52` | -0.0671 | 0.1152 | -0.2069 | 0.6483 | 0.9543 | 0.0% |
| `backbone.blocks.6.0.se.conv_expand.weight` | `weight` | `[1248, 52, 1, 1]` | `float32` | `64,896` | -0.0152 | 0.1423 | -0.8745 | 1.1031 | 36.4642 | 0.0% |
| `backbone.blocks.6.0.se.conv_expand.bias` | `bias` | `[1248]` | `float32` | `1,248` | 0.0571 | 0.2572 | -4.1949 | 3.7491 | 9.3030 | 0.0% |
| `backbone.blocks.6.0.conv_pwl.weight` | `weight` | `[352, 1248, 1, 1]` | `float32` | `439,296` | -0.0000 | 0.1218 | -0.9574 | 0.9999 | 80.7022 | 0.0% |
| `backbone.blocks.6.0.bn3.weight` | `weight` | `[352]` | `float32` | `352` | 4.5653 | 0.5497 | 4.0563 | 8.7641 | 86.2689 | 0.0% |
| `backbone.blocks.6.0.bn3.bias` | `bias` | `[352]` | `float32` | `352` | 0.0028 | 0.0396 | -0.1908 | 0.2085 | 0.7445 | 0.0% |
| `backbone.blocks.6.0.bn3.running_mean` | `running_mean` | `[352]` | `float32` | `352` | -0.0670 | 1.3144 | -5.8275 | 3.7481 | 24.6571 | 0.0% |
| `backbone.blocks.6.0.bn3.running_var` | `running_var` | `[352]` | `float32` | `352` | 58.2590 | 72.8657 | 10.7630 | 1059.3182 | 1748.8081 | 0.0% |
| `backbone.blocks.6.0.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.1.conv_pw.weight` | `weight` | `[2112, 352, 1, 1]` | `float32` | `743,424` | -0.0011 | 0.1004 | -0.7671 | 0.9876 | 86.5763 | 0.0% |
| `backbone.blocks.6.1.bn1.weight` | `weight` | `[2112]` | `float32` | `2,112` | 1.0398 | 0.5729 | -1.4980 | 2.8607 | 54.5579 | 0.0% |
| `backbone.blocks.6.1.bn1.bias` | `bias` | `[2112]` | `float32` | `2,112` | -0.8665 | 1.2549 | -5.2051 | 3.4211 | 70.0723 | 0.0% |
| `backbone.blocks.6.1.bn1.running_mean` | `running_mean` | `[2112]` | `float32` | `2,112` | -0.1545 | 0.1657 | -0.6476 | 0.4078 | 10.4126 | 0.0% |
| `backbone.blocks.6.1.bn1.running_var` | `running_var` | `[2112]` | `float32` | `2,112` | 337.6018 | 268.1418 | 20.0728 | 2336.5027 | 19811.5156 | 0.0% |
| `backbone.blocks.6.1.bn1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.1.conv_dw.weight` | `weight` | `[2112, 1, 3, 3]` | `float32` | `19,008` | 0.0475 | 0.1272 | -0.9465 | 1.0948 | 18.7191 | 0.0% |
| `backbone.blocks.6.1.bn2.weight` | `weight` | `[2112]` | `float32` | `2,112` | 1.9597 | 0.7338 | 0.3009 | 5.0090 | 96.1663 | 0.0% |
| `backbone.blocks.6.1.bn2.bias` | `bias` | `[2112]` | `float32` | `2,112` | -2.2335 | 2.3100 | -9.7101 | 0.7509 | 147.6493 | 0.0% |
| `backbone.blocks.6.1.bn2.running_mean` | `running_mean` | `[2112]` | `float32` | `2,112` | -0.0930 | 0.2455 | -2.4064 | 2.0133 | 12.0599 | 0.0% |
| `backbone.blocks.6.1.bn2.running_var` | `running_var` | `[2112]` | `float32` | `2,112` | 0.0918 | 0.2399 | 0.0000 | 4.7047 | 11.8019 | 0.0% |
| `backbone.blocks.6.1.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.blocks.6.1.se.conv_reduce.weight` | `weight` | `[88, 2112, 1, 1]` | `float32` | `185,856` | -0.0074 | 0.1071 | -0.8518 | 1.0166 | 46.2689 | 0.0% |
| `backbone.blocks.6.1.se.conv_reduce.bias` | `bias` | `[88]` | `float32` | `88` | 0.0773 | 0.1262 | -0.0638 | 1.0264 | 1.3829 | 0.0% |
| `backbone.blocks.6.1.se.conv_expand.weight` | `weight` | `[2112, 88, 1, 1]` | `float32` | `185,856` | -0.0340 | 0.1251 | -0.9301 | 0.8099 | 55.8836 | 0.0% |
| `backbone.blocks.6.1.se.conv_expand.bias` | `bias` | `[2112]` | `float32` | `2,112` | 0.0166 | 0.1173 | -1.5854 | 1.2911 | 5.4434 | 0.0% |
| `backbone.blocks.6.1.conv_pwl.weight` | `weight` | `[352, 2112, 1, 1]` | `float32` | `743,424` | -0.0001 | 0.0950 | -0.9301 | 0.8051 | 81.9072 | 0.0% |
| `backbone.blocks.6.1.bn3.weight` | `weight` | `[352]` | `float32` | `352` | 2.6672 | 0.5413 | 1.6830 | 8.3817 | 51.0589 | 0.0% |
| `backbone.blocks.6.1.bn3.bias` | `bias` | `[352]` | `float32` | `352` | -0.0240 | 0.4738 | -4.8762 | 1.3794 | 8.8886 | 0.0% |
| `backbone.blocks.6.1.bn3.running_mean` | `running_mean` | `[352]` | `float32` | `352` | 0.0068 | 0.7145 | -1.5930 | 1.9025 | 13.3861 | 0.0% |
| `backbone.blocks.6.1.bn3.running_var` | `running_var` | `[352]` | `float32` | `352` | 26.2421 | 15.4254 | 3.9959 | 113.3132 | 570.8948 | 0.0% |
| `backbone.blocks.6.1.bn3.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `backbone.conv_head.weight` | `weight` | `[1408, 352, 1, 1]` | `float32` | `495,616` | 0.0007 | 0.1101 | -0.6370 | 0.5664 | 77.5437 | 0.0% |
| `backbone.bn2.weight` | `weight` | `[1408]` | `float32` | `1,408` | 2.4400 | 0.3866 | 1.4171 | 3.7534 | 92.6985 | 0.0% |
| `backbone.bn2.bias` | `bias` | `[1408]` | `float32` | `1,408` | -1.1963 | 0.4017 | -2.8693 | 0.2711 | 47.3506 | 0.0% |
| `backbone.bn2.running_mean` | `running_mean` | `[1408]` | `float32` | `1,408` | -2.0010 | 0.9080 | -4.4788 | 0.9630 | 82.4468 | 0.0% |
| `backbone.bn2.running_var` | `running_var` | `[1408]` | `float32` | `1,408` | 588.6050 | 375.2767 | 74.6516 | 3097.0925 | 26190.8652 | 0.0% |
| `backbone.bn2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 1215412.0000 | 0.0000 | 1215412.0000 | 1215412.0000 | 1215412.0000 | 0.0% |
| `vis_proj.0.weight` | `weight` | `[256, 1408]` | `float32` | `360,448` | -0.0002 | 0.0271 | -0.1561 | 0.1731 | 16.2490 | 0.0% |
| `vis_proj.0.bias` | `bias` | `[256]` | `float32` | `256` | -0.0004 | 0.0182 | -0.0449 | 0.0430 | 0.2902 | 0.0% |
| `vis_proj.1.weight` | `weight` | `[256]` | `float32` | `256` | 1.0006 | 0.0188 | 0.9104 | 1.0541 | 16.0131 | 0.0% |
| `vis_proj.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.0173 | 0.0093 | -0.0422 | 0.0133 | 0.3136 | 0.0% |
| `geo_enc.0.weight` | `weight` | `[128, 84]` | `float32` | `10,752` | -0.0001 | 0.0689 | -0.1976 | 0.1976 | 7.1463 | 0.0% |
| `geo_enc.0.bias` | `bias` | `[128]` | `float32` | `128` | 0.0046 | 0.0618 | -0.1265 | 0.1348 | 0.6979 | 0.0% |
| `geo_enc.1.weight` | `weight` | `[128]` | `float32` | `128` | 1.0037 | 0.0218 | 0.9519 | 1.0690 | 11.3586 | 0.0% |
| `geo_enc.1.bias` | `bias` | `[128]` | `float32` | `128` | -0.0240 | 0.0167 | -0.0621 | 0.0182 | 0.3304 | 0.0% |
| `geo_enc.4.weight` | `weight` | `[128, 128]` | `float32` | `16,384` | 0.0010 | 0.0579 | -0.1885 | 0.1789 | 7.4097 | 0.0% |
| `geo_enc.4.bias` | `bias` | `[128]` | `float32` | `128` | 0.0092 | 0.0512 | -0.0898 | 0.1081 | 0.5868 | 0.0% |
| `geo_enc.5.weight` | `weight` | `[128]` | `float32` | `128` | 1.0045 | 0.0203 | 0.9571 | 1.0552 | 11.3668 | 0.0% |
| `geo_enc.5.bias` | `bias` | `[128]` | `float32` | `128` | -0.0150 | 0.0133 | -0.0437 | 0.0273 | 0.2268 | 0.0% |
| `cross_gate.0.weight` | `weight` | `[128, 384]` | `float32` | `49,152` | -0.0031 | 0.0428 | -0.1691 | 0.1990 | 9.5033 | 0.0% |
| `cross_gate.0.bias` | `bias` | `[128]` | `float32` | `128` | -0.0124 | 0.0338 | -0.0712 | 0.0545 | 0.4063 | 0.0% |
| `fusion_head.0.weight` | `weight` | `[256, 384]` | `float32` | `98,304` | -0.0006 | 0.0394 | -0.2530 | 0.1607 | 12.3620 | 0.0% |
| `fusion_head.0.bias` | `bias` | `[256]` | `float32` | `256` | 0.0014 | 0.0362 | -0.1821 | 0.0973 | 0.5792 | 0.0% |
| `fusion_head.1.weight` | `weight` | `[256]` | `float32` | `256` | 1.0492 | 0.0592 | 0.8300 | 1.2882 | 16.8135 | 0.0% |
| `fusion_head.1.bias` | `bias` | `[256]` | `float32` | `256` | 0.0170 | 0.0238 | -0.0646 | 0.1037 | 0.4674 | 0.0% |
| `fusion_head.4.weight` | `weight` | `[6, 256]` | `float32` | `1,536` | -0.0099 | 0.0686 | -0.2296 | 0.2327 | 2.7146 | 0.0% |
| `fusion_head.4.bias` | `bias` | `[6]` | `float32` | `6` | -0.0001 | 0.0346 | -0.0422 | 0.0572 | 0.0774 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T17:27:58.833921+00:00.</sub>