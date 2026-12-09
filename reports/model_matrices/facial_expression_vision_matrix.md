# Model Evaluation Matrix: Facial Expression Meaning-Shift Vision Net (EfficientNet-B0)

> **Model ID:** `facial_expression_vision`  
> **Task:** Multimodal RGB Face Crop Meaning-Shift Classification (6-Class)  
> **Architecture:** ViT-Distilled EfficientNet-B0 Vision Backbone (160x160x3 RGB -> 6)  
> **File:** `models\weights\facial_expression_vision.pth` (15.59 MB)  
> **Last Modified:** 2026-12-08T09:24:47.517804+00:00  
> **Total Parameters:** `4,057,305` (3,984,880 weights, 30,354 biases)  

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
| **Latency Cpu Ms** | **26.0360** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rgb_mean` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 0.4490 | 0.0400 | 0.4060 | 0.4850 | 0.7797 | 0.0% |
| `rgb_inv_std` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 4.4252 | 0.0515 | 4.3668 | 4.4643 | 7.6650 | 0.0% |
| `backbone.features.0.0.weight` | `weight` | `[32, 3, 3, 3]` | `float32` | `864` | -0.0021 | 0.4746 | -2.5309 | 2.3636 | 13.9418 | 0.0% |
| `backbone.features.0.1.weight` | `weight` | `[32]` | `float32` | `32` | 2.5125 | 2.3951 | -0.4982 | 10.8269 | 19.4896 | 0.0% |
| `backbone.features.0.1.bias` | `bias` | `[32]` | `float32` | `32` | 1.2928 | 5.1212 | -13.1316 | 10.7475 | 29.4366 | 0.0% |
| `backbone.features.0.1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | 0.0595 | 0.5916 | -1.4469 | 1.6587 | 3.3110 | 0.0% |
| `backbone.features.0.1.running_var` | `running_var` | `[32]` | `float32` | `32` | 8.1429 | 9.6238 | 0.2889 | 45.7774 | 70.6607 | 0.0% |
| `backbone.features.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.1.0.block.0.0.weight` | `weight` | `[32, 1, 3, 3]` | `float32` | `288` | -0.0146 | 0.6986 | -2.4619 | 3.6379 | 11.8370 | 0.0% |
| `backbone.features.1.0.block.0.1.weight` | `weight` | `[32]` | `float32` | `32` | 2.0563 | 1.8280 | -2.2514 | 6.4555 | 15.4560 | 0.0% |
| `backbone.features.1.0.block.0.1.bias` | `bias` | `[32]` | `float32` | `32` | 2.2874 | 3.4721 | -2.4676 | 9.8878 | 23.2627 | 0.0% |
| `backbone.features.1.0.block.0.1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | -0.4639 | 1.7342 | -6.1734 | 2.9588 | 10.0058 | 0.0% |
| `backbone.features.1.0.block.0.1.running_var` | `running_var` | `[32]` | `float32` | `32` | 16.9960 | 48.2551 | 0.0023 | 210.4530 | 285.3575 | 0.0% |
| `backbone.features.1.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.1.0.block.1.fc1.weight` | `weight` | `[8, 32, 1, 1]` | `float32` | `256` | -0.0443 | 0.2052 | -1.1131 | 0.6949 | 3.3528 | 0.0% |
| `backbone.features.1.0.block.1.fc1.bias` | `bias` | `[8]` | `float32` | `8` | -1.1869 | 0.5576 | -1.8091 | -0.1342 | 3.6670 | 0.0% |
| `backbone.features.1.0.block.1.fc2.weight` | `weight` | `[32, 8, 1, 1]` | `float32` | `256` | -0.0358 | 0.2501 | -1.1890 | 0.6831 | 4.0345 | 0.0% |
| `backbone.features.1.0.block.1.fc2.bias` | `bias` | `[32]` | `float32` | `32` | 0.7558 | 1.7870 | -2.1253 | 4.2527 | 10.8296 | 0.0% |
| `backbone.features.1.0.block.2.0.weight` | `weight` | `[16, 32, 1, 1]` | `float32` | `512` | 0.0230 | 0.3998 | -1.2558 | 1.8483 | 9.0519 | 0.0% |
| `backbone.features.1.0.block.2.1.weight` | `weight` | `[16]` | `float32` | `16` | 6.3423 | 0.6585 | 4.9833 | 7.2972 | 25.4969 | 0.0% |
| `backbone.features.1.0.block.2.1.bias` | `bias` | `[16]` | `float32` | `16` | 0.0028 | 0.0119 | -0.0245 | 0.0244 | 0.0474 | 0.0% |
| `backbone.features.1.0.block.2.1.running_mean` | `running_mean` | `[16]` | `float32` | `16` | 2.0954 | 6.5287 | -11.1755 | 13.0533 | 26.6386 | 0.0% |
| `backbone.features.1.0.block.2.1.running_var` | `running_var` | `[16]` | `float32` | `16` | 3.9908 | 2.1751 | 0.9561 | 8.5416 | 18.0496 | 0.0% |
| `backbone.features.1.0.block.2.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.0.block.0.0.weight` | `weight` | `[96, 16, 1, 1]` | `float32` | `1,536` | -0.0060 | 0.3120 | -1.9354 | 1.7689 | 12.2281 | 0.0% |
| `backbone.features.2.0.block.0.1.weight` | `weight` | `[96]` | `float32` | `96` | 3.1516 | 2.8054 | -0.8281 | 10.2473 | 41.2453 | 0.0% |
| `backbone.features.2.0.block.0.1.bias` | `bias` | `[96]` | `float32` | `96` | 1.1931 | 1.7591 | -5.1710 | 5.1744 | 20.7510 | 0.0% |
| `backbone.features.2.0.block.0.1.running_mean` | `running_mean` | `[96]` | `float32` | `96` | 0.0008 | 0.0213 | -0.0847 | 0.0731 | 0.2079 | 0.0% |
| `backbone.features.2.0.block.0.1.running_var` | `running_var` | `[96]` | `float32` | `96` | 63.6799 | 55.1727 | 7.1658 | 259.5053 | 823.6962 | 0.0% |
| `backbone.features.2.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.0.block.1.0.weight` | `weight` | `[96, 1, 3, 3]` | `float32` | `864` | -0.0056 | 0.2788 | -0.8634 | 0.8444 | 8.1928 | 0.0% |
| `backbone.features.2.0.block.1.1.weight` | `weight` | `[96]` | `float32` | `96` | 5.5212 | 2.1559 | 1.9994 | 12.0037 | 58.0344 | 0.0% |
| `backbone.features.2.0.block.1.1.bias` | `bias` | `[96]` | `float32` | `96` | 1.8166 | 2.9360 | -3.0185 | 15.5834 | 33.7001 | 0.0% |
| `backbone.features.2.0.block.1.1.running_mean` | `running_mean` | `[96]` | `float32` | `96` | -0.4224 | 2.8588 | -12.5879 | 7.5975 | 28.1696 | 0.0% |
| `backbone.features.2.0.block.1.1.running_var` | `running_var` | `[96]` | `float32` | `96` | 10.3061 | 17.5433 | 0.0004 | 81.7196 | 198.5815 | 0.0% |
| `backbone.features.2.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.0.block.2.fc1.weight` | `weight` | `[4, 96, 1, 1]` | `float32` | `384` | -0.0103 | 0.1185 | -0.4368 | 0.3179 | 2.3281 | 0.0% |
| `backbone.features.2.0.block.2.fc1.bias` | `bias` | `[4]` | `float32` | `4` | 0.5487 | 0.9304 | -0.1548 | 1.8802 | 1.9496 | 0.0% |
| `backbone.features.2.0.block.2.fc2.weight` | `weight` | `[96, 4, 1, 1]` | `float32` | `384` | 0.0466 | 0.1546 | -1.1335 | 0.3749 | 3.1613 | 0.0% |
| `backbone.features.2.0.block.2.fc2.bias` | `bias` | `[96]` | `float32` | `96` | 1.1261 | 0.7241 | -1.7947 | 3.0621 | 13.0979 | 0.0% |
| `backbone.features.2.0.block.3.0.weight` | `weight` | `[24, 96, 1, 1]` | `float32` | `2,304` | -0.0080 | 0.2927 | -1.7638 | 1.7057 | 14.0512 | 0.0% |
| `backbone.features.2.0.block.3.1.weight` | `weight` | `[24]` | `float32` | `24` | 6.8978 | 1.3623 | 3.4302 | 8.9517 | 34.4182 | 0.0% |
| `backbone.features.2.0.block.3.1.bias` | `bias` | `[24]` | `float32` | `24` | 0.0040 | 0.0088 | -0.0121 | 0.0210 | 0.0467 | 0.0% |
| `backbone.features.2.0.block.3.1.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -2.3342 | 11.8144 | -21.8788 | 23.0728 | 57.8021 | 0.0% |
| `backbone.features.2.0.block.3.1.running_var` | `running_var` | `[24]` | `float32` | `24` | 111.5919 | 90.1549 | 15.3024 | 433.2647 | 696.9994 | 0.0% |
| `backbone.features.2.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.1.block.0.0.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | -0.0059 | 0.2044 | -1.1202 | 1.2553 | 12.0173 | 0.0% |
| `backbone.features.2.1.block.0.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.7407 | 1.3207 | -0.6603 | 7.5899 | 26.1869 | 0.0% |
| `backbone.features.2.1.block.0.1.bias` | `bias` | `[144]` | `float32` | `144` | 0.4856 | 1.9258 | -7.4572 | 4.9380 | 23.7547 | 0.0% |
| `backbone.features.2.1.block.0.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.0018 | 0.0104 | -0.0290 | 0.0259 | 0.1264 | 0.0% |
| `backbone.features.2.1.block.0.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 69.8927 | 70.2432 | 15.8372 | 477.3900 | 1187.0195 | 0.0% |
| `backbone.features.2.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.1.block.1.0.weight` | `weight` | `[144, 1, 3, 3]` | `float32` | `1,296` | 0.0037 | 0.2805 | -1.3834 | 1.3752 | 10.0941 | 0.0% |
| `backbone.features.2.1.block.1.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.8653 | 0.7337 | 0.6123 | 4.3404 | 24.0412 | 0.0% |
| `backbone.features.2.1.block.1.1.bias` | `bias` | `[144]` | `float32` | `144` | 0.0321 | 1.2617 | -3.7176 | 2.6100 | 15.0933 | 0.0% |
| `backbone.features.2.1.block.1.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.1454 | 0.9475 | -4.1399 | 2.6193 | 11.4642 | 0.0% |
| `backbone.features.2.1.block.1.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 0.6771 | 1.0304 | 0.0004 | 6.0412 | 14.7598 | 0.0% |
| `backbone.features.2.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.2.1.block.2.fc1.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0024 | 0.1702 | -0.9614 | 0.9826 | 5.0008 | 0.0% |
| `backbone.features.2.1.block.2.fc1.bias` | `bias` | `[6]` | `float32` | `6` | 1.0957 | 1.3896 | -0.7479 | 2.6012 | 4.1058 | 0.0% |
| `backbone.features.2.1.block.2.fc2.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | -0.0083 | 0.1821 | -0.7354 | 0.6945 | 5.3542 | 0.0% |
| `backbone.features.2.1.block.2.fc2.bias` | `bias` | `[144]` | `float32` | `144` | 0.9927 | 1.0857 | -2.4042 | 3.8912 | 17.6201 | 0.0% |
| `backbone.features.2.1.block.3.0.weight` | `weight` | `[24, 144, 1, 1]` | `float32` | `3,456` | -0.0003 | 0.1887 | -0.9343 | 0.9478 | 11.0932 | 0.0% |
| `backbone.features.2.1.block.3.1.weight` | `weight` | `[24]` | `float32` | `24` | 4.2310 | 2.2778 | -2.5569 | 8.1866 | 23.4299 | 0.0% |
| `backbone.features.2.1.block.3.1.bias` | `bias` | `[24]` | `float32` | `24` | -0.1989 | 2.5121 | -5.2068 | 4.7123 | 12.0868 | 0.0% |
| `backbone.features.2.1.block.3.1.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -0.1588 | 1.8308 | -2.7642 | 4.1771 | 8.8147 | 0.0% |
| `backbone.features.2.1.block.3.1.running_var` | `running_var` | `[24]` | `float32` | `24` | 3.1362 | 0.9778 | 1.1371 | 4.8616 | 16.0641 | 0.0% |
| `backbone.features.2.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.0.block.0.0.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | 0.0002 | 0.2648 | -1.4238 | 1.5933 | 15.5633 | 0.0% |
| `backbone.features.3.0.block.0.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.2792 | 0.9932 | -1.6023 | 6.4138 | 19.4089 | 0.0% |
| `backbone.features.3.0.block.0.1.bias` | `bias` | `[144]` | `float32` | `144` | -0.1173 | 1.3809 | -5.3031 | 4.8830 | 16.5731 | 0.0% |
| `backbone.features.3.0.block.0.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -1.7786 | 2.6225 | -10.8857 | 10.5165 | 37.9348 | 0.0% |
| `backbone.features.3.0.block.0.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 142.9051 | 98.9996 | 18.6132 | 494.6064 | 2083.8147 | 0.0% |
| `backbone.features.3.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.0.block.1.0.weight` | `weight` | `[144, 1, 5, 5]` | `float32` | `3,600` | -0.0045 | 0.1783 | -0.7329 | 0.8053 | 10.6982 | 0.0% |
| `backbone.features.3.0.block.1.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.6759 | 1.3729 | 0.5720 | 11.1743 | 25.9609 | 0.0% |
| `backbone.features.3.0.block.1.1.bias` | `bias` | `[144]` | `float32` | `144` | 1.1375 | 1.4879 | -3.5417 | 4.6062 | 22.4256 | 0.0% |
| `backbone.features.3.0.block.1.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.4856 | 1.4918 | -7.9074 | 3.4230 | 18.7671 | 0.0% |
| `backbone.features.3.0.block.1.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 1.6061 | 3.6832 | 0.0002 | 28.2573 | 48.0771 | 0.0% |
| `backbone.features.3.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.0.block.2.fc1.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0008 | 0.1731 | -1.7432 | 1.0969 | 5.0839 | 0.0% |
| `backbone.features.3.0.block.2.fc1.bias` | `bias` | `[6]` | `float32` | `6` | 0.8039 | 0.5144 | 0.2132 | 1.5801 | 2.2804 | 0.0% |
| `backbone.features.3.0.block.2.fc2.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | 0.0316 | 0.1488 | -1.3370 | 1.0139 | 4.4678 | 0.0% |
| `backbone.features.3.0.block.2.fc2.bias` | `bias` | `[144]` | `float32` | `144` | 1.4379 | 0.8623 | -1.5760 | 3.4761 | 20.1007 | 0.0% |
| `backbone.features.3.0.block.3.0.weight` | `weight` | `[40, 144, 1, 1]` | `float32` | `5,760` | -0.0013 | 0.2221 | -1.2778 | 1.3638 | 16.8525 | 0.0% |
| `backbone.features.3.0.block.3.1.weight` | `weight` | `[40]` | `float32` | `40` | 6.2951 | 1.0601 | 5.0442 | 9.9743 | 40.3605 | 0.0% |
| `backbone.features.3.0.block.3.1.bias` | `bias` | `[40]` | `float32` | `40` | 0.0005 | 0.0107 | -0.0215 | 0.0246 | 0.0671 | 0.0% |
| `backbone.features.3.0.block.3.1.running_mean` | `running_mean` | `[40]` | `float32` | `40` | -0.1061 | 4.2743 | -9.8392 | 9.8874 | 26.7016 | 0.0% |
| `backbone.features.3.0.block.3.1.running_var` | `running_var` | `[40]` | `float32` | `40` | 9.5008 | 8.8396 | 2.6932 | 50.7601 | 81.5969 | 0.0% |
| `backbone.features.3.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.1.block.0.0.weight` | `weight` | `[240, 40, 1, 1]` | `float32` | `9,600` | 0.0007 | 0.1306 | -0.7232 | 0.6524 | 12.7928 | 0.0% |
| `backbone.features.3.1.block.0.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.1082 | 0.8805 | -1.2862 | 3.5885 | 21.9097 | 0.0% |
| `backbone.features.3.1.block.0.1.bias` | `bias` | `[240]` | `float32` | `240` | 0.2150 | 1.1572 | -4.6894 | 3.8725 | 18.1970 | 0.0% |
| `backbone.features.3.1.block.0.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.0008 | 0.0095 | -0.0340 | 0.0277 | 0.1472 | 0.0% |
| `backbone.features.3.1.block.0.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 38.5976 | 19.1021 | 11.8930 | 119.0492 | 666.8994 | 0.0% |
| `backbone.features.3.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.1.block.1.0.weight` | `weight` | `[240, 1, 5, 5]` | `float32` | `6,000` | -0.0047 | 0.1457 | -1.0750 | 1.1773 | 11.2926 | 0.0% |
| `backbone.features.3.1.block.1.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.5432 | 0.8450 | -0.6165 | 4.6628 | 27.2433 | 0.0% |
| `backbone.features.3.1.block.1.1.bias` | `bias` | `[240]` | `float32` | `240` | -0.6121 | 1.1114 | -4.3793 | 2.0446 | 19.6250 | 0.0% |
| `backbone.features.3.1.block.1.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.2209 | 0.6503 | -3.3642 | 1.2218 | 10.6195 | 0.0% |
| `backbone.features.3.1.block.1.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 0.4520 | 0.7464 | 0.0002 | 4.2958 | 13.4977 | 0.0% |
| `backbone.features.3.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.3.1.block.2.fc1.weight` | `weight` | `[10, 240, 1, 1]` | `float32` | `2,400` | -0.0003 | 0.1286 | -1.0242 | 1.0523 | 6.2971 | 0.0% |
| `backbone.features.3.1.block.2.fc1.bias` | `bias` | `[10]` | `float32` | `10` | 1.1809 | 0.6429 | -0.0797 | 2.4893 | 4.2030 | 0.0% |
| `backbone.features.3.1.block.2.fc2.weight` | `weight` | `[240, 10, 1, 1]` | `float32` | `2,400` | 0.0082 | 0.1472 | -1.0174 | 1.0502 | 7.2215 | 0.0% |
| `backbone.features.3.1.block.2.fc2.bias` | `bias` | `[240]` | `float32` | `240` | -0.0546 | 1.1857 | -3.1472 | 2.8880 | 18.3505 | 0.0% |
| `backbone.features.3.1.block.3.0.weight` | `weight` | `[40, 240, 1, 1]` | `float32` | `9,600` | -0.0003 | 0.1271 | -0.6932 | 0.6692 | 12.4497 | 0.0% |
| `backbone.features.3.1.block.3.1.weight` | `weight` | `[40]` | `float32` | `40` | 2.6835 | 1.3283 | 1.2709 | 6.7230 | 18.8905 | 0.0% |
| `backbone.features.3.1.block.3.1.bias` | `bias` | `[40]` | `float32` | `40` | -0.2373 | 1.3481 | -3.6884 | 2.8244 | 8.5514 | 0.0% |
| `backbone.features.3.1.block.3.1.running_mean` | `running_mean` | `[40]` | `float32` | `40` | -0.0460 | 0.4473 | -0.8434 | 1.0152 | 2.8086 | 0.0% |
| `backbone.features.3.1.block.3.1.running_var` | `running_var` | `[40]` | `float32` | `40` | 0.3930 | 0.1780 | 0.2006 | 1.0949 | 2.7228 | 0.0% |
| `backbone.features.3.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.0.block.0.0.weight` | `weight` | `[240, 40, 1, 1]` | `float32` | `9,600` | -0.0014 | 0.1946 | -0.9819 | 1.0800 | 19.0693 | 0.0% |
| `backbone.features.4.0.block.0.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.1670 | 0.6801 | -1.6270 | 3.0320 | 20.9138 | 0.0% |
| `backbone.features.4.0.block.0.1.bias` | `bias` | `[240]` | `float32` | `240` | -0.3953 | 1.0629 | -3.0632 | 3.8180 | 17.5365 | 0.0% |
| `backbone.features.4.0.block.0.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.8917 | 1.1540 | -6.5178 | 2.3509 | 22.5634 | 0.0% |
| `backbone.features.4.0.block.0.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 130.5997 | 78.8606 | 11.3203 | 770.3660 | 2362.1694 | 0.0% |
| `backbone.features.4.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.0.block.1.0.weight` | `weight` | `[240, 1, 3, 3]` | `float32` | `2,160` | -0.0041 | 0.1794 | -0.5605 | 0.4552 | 8.3395 | 0.0% |
| `backbone.features.4.0.block.1.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.2161 | 0.4725 | 0.3731 | 3.3987 | 20.2060 | 0.0% |
| `backbone.features.4.0.block.1.1.bias` | `bias` | `[240]` | `float32` | `240` | 1.3517 | 1.5371 | -3.8685 | 5.6870 | 31.6730 | 0.0% |
| `backbone.features.4.0.block.1.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.4145 | 0.7475 | -5.0471 | 0.8690 | 13.2207 | 0.0% |
| `backbone.features.4.0.block.1.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 0.3862 | 0.7045 | 0.0005 | 3.8377 | 12.4269 | 0.0% |
| `backbone.features.4.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.0.block.2.fc1.weight` | `weight` | `[10, 240, 1, 1]` | `float32` | `2,400` | -0.0069 | 0.0783 | -0.4466 | 0.3800 | 3.8508 | 0.0% |
| `backbone.features.4.0.block.2.fc1.bias` | `bias` | `[10]` | `float32` | `10` | -0.0406 | 0.2886 | -0.4095 | 0.3451 | 0.8753 | 0.0% |
| `backbone.features.4.0.block.2.fc2.weight` | `weight` | `[240, 10, 1, 1]` | `float32` | `2,400` | -0.0242 | 0.1088 | -0.8033 | 0.5763 | 5.4607 | 0.0% |
| `backbone.features.4.0.block.2.fc2.bias` | `bias` | `[240]` | `float32` | `240` | 0.7218 | 1.5983 | -1.5567 | 3.3975 | 27.1225 | 0.0% |
| `backbone.features.4.0.block.3.0.weight` | `weight` | `[80, 240, 1, 1]` | `float32` | `19,200` | -0.0007 | 0.1595 | -1.0748 | 0.9333 | 22.0954 | 0.0% |
| `backbone.features.4.0.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 5.4320 | 1.0945 | 2.7333 | 9.2888 | 49.5498 | 0.0% |
| `backbone.features.4.0.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0031 | 0.0124 | -0.0374 | 0.0261 | 0.1134 | 0.0% |
| `backbone.features.4.0.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.1526 | 2.4409 | -7.7896 | 7.3273 | 21.7377 | 0.0% |
| `backbone.features.4.0.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 1.6789 | 2.1678 | 0.2740 | 15.6008 | 24.4280 | 0.0% |
| `backbone.features.4.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.1.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | -0.0009 | 0.0863 | -0.6521 | 0.5058 | 16.9067 | 0.0% |
| `backbone.features.4.1.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 0.9857 | 0.6450 | -0.7488 | 2.9690 | 25.8000 | 0.0% |
| `backbone.features.4.1.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0089 | 1.3009 | -7.5730 | 2.8720 | 28.4713 | 0.0% |
| `backbone.features.4.1.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | 0.0004 | 0.0097 | -0.0314 | 0.0259 | 0.2132 | 0.0% |
| `backbone.features.4.1.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 25.6528 | 10.1590 | 8.5961 | 83.8534 | 604.4056 | 0.0% |
| `backbone.features.4.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.1.block.1.0.weight` | `weight` | `[480, 1, 3, 3]` | `float32` | `4,320` | -0.0037 | 0.1306 | -0.6897 | 0.6596 | 8.5878 | 0.0% |
| `backbone.features.4.1.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.5035 | 0.7525 | 0.2353 | 5.0626 | 36.8291 | 0.0% |
| `backbone.features.4.1.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.7246 | 0.9458 | -4.1536 | 1.2727 | 26.0879 | 0.0% |
| `backbone.features.4.1.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.0944 | 0.3095 | -2.4810 | 1.3655 | 7.0828 | 0.0% |
| `backbone.features.4.1.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.0882 | 0.1458 | 0.0001 | 1.1603 | 3.7304 | 0.0% |
| `backbone.features.4.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.1.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | 0.0031 | 0.1019 | -1.1382 | 1.4058 | 9.9850 | 0.0% |
| `backbone.features.4.1.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9497 | 0.5905 | -0.2705 | 1.9886 | 4.9662 | 0.0% |
| `backbone.features.4.1.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0140 | 0.1175 | -0.9876 | 1.2054 | 11.5946 | 0.0% |
| `backbone.features.4.1.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | -0.1594 | 0.8743 | -3.4279 | 1.4910 | 19.4511 | 0.0% |
| `backbone.features.4.1.block.3.0.weight` | `weight` | `[80, 480, 1, 1]` | `float32` | `38,400` | -0.0000 | 0.0803 | -0.7085 | 0.4420 | 15.7437 | 0.0% |
| `backbone.features.4.1.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 2.0171 | 0.7263 | 0.9191 | 5.0378 | 19.1614 | 0.0% |
| `backbone.features.4.1.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0771 | 0.7710 | -2.8911 | 1.4418 | 6.8872 | 0.0% |
| `backbone.features.4.1.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.0211 | 0.2367 | -0.5617 | 0.7140 | 2.1126 | 0.0% |
| `backbone.features.4.1.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 0.1271 | 0.0363 | 0.0719 | 0.3058 | 1.1818 | 0.0% |
| `backbone.features.4.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.2.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | 0.0002 | 0.0860 | -0.5179 | 0.6267 | 16.8443 | 0.0% |
| `backbone.features.4.2.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 0.9336 | 0.6206 | -1.0758 | 2.7597 | 24.5539 | 0.0% |
| `backbone.features.4.2.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0096 | 1.1315 | -6.2739 | 3.5323 | 24.7657 | 0.0% |
| `backbone.features.4.2.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.3066 | 0.6243 | -2.4384 | 1.7012 | 15.2258 | 0.0% |
| `backbone.features.4.2.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 31.8960 | 16.4894 | 5.8540 | 104.9412 | 786.4927 | 0.0% |
| `backbone.features.4.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.2.block.1.0.weight` | `weight` | `[480, 1, 3, 3]` | `float32` | `4,320` | -0.0043 | 0.1239 | -0.6220 | 0.6078 | 8.1449 | 0.0% |
| `backbone.features.4.2.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.3073 | 0.7120 | 0.1849 | 5.5803 | 32.6066 | 0.0% |
| `backbone.features.4.2.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.6959 | 0.9426 | -3.7597 | 1.1874 | 25.6528 | 0.0% |
| `backbone.features.4.2.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.0964 | 0.3240 | -1.5213 | 2.4837 | 7.3996 | 0.0% |
| `backbone.features.4.2.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.0766 | 0.1415 | 0.0001 | 1.4173 | 3.5211 | 0.0% |
| `backbone.features.4.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.4.2.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | 0.0027 | 0.0936 | -1.3186 | 1.3306 | 9.1771 | 0.0% |
| `backbone.features.4.2.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9051 | 0.4440 | 0.0207 | 2.0491 | 4.4865 | 0.0% |
| `backbone.features.4.2.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0114 | 0.1102 | -0.8033 | 1.1440 | 10.8511 | 0.0% |
| `backbone.features.4.2.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | -0.3267 | 0.9564 | -3.9387 | 1.5602 | 22.1222 | 0.0% |
| `backbone.features.4.2.block.3.0.weight` | `weight` | `[80, 480, 1, 1]` | `float32` | `38,400` | -0.0010 | 0.0771 | -0.4802 | 0.4978 | 15.1050 | 0.0% |
| `backbone.features.4.2.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.8383 | 0.6075 | 0.8158 | 4.4752 | 17.3057 | 0.0% |
| `backbone.features.4.2.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0827 | 0.6576 | -2.0354 | 1.5265 | 5.8913 | 0.0% |
| `backbone.features.4.2.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.0076 | 0.1818 | -0.4084 | 0.4499 | 1.6171 | 0.0% |
| `backbone.features.4.2.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 0.0645 | 0.0194 | 0.0394 | 0.1266 | 0.6018 | 0.0% |
| `backbone.features.4.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.0.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | 0.0031 | 0.1190 | -0.8100 | 0.8878 | 23.3200 | 0.0% |
| `backbone.features.5.0.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.0675 | 0.8373 | -1.1469 | 4.6619 | 29.7109 | 0.0% |
| `backbone.features.5.0.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0033 | 1.0036 | -3.9276 | 6.2975 | 21.9648 | 0.0% |
| `backbone.features.5.0.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.8922 | 1.1300 | -5.6463 | 3.1805 | 31.5238 | 0.0% |
| `backbone.features.5.0.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 70.1016 | 30.7628 | 17.5593 | 198.8106 | 1676.9409 | 0.0% |
| `backbone.features.5.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.0.block.1.0.weight` | `weight` | `[480, 1, 5, 5]` | `float32` | `12,000` | -0.0097 | 0.1491 | -1.2088 | 1.2366 | 16.3705 | 0.0% |
| `backbone.features.5.0.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.1488 | 0.5934 | 0.1864 | 4.6891 | 28.3228 | 0.0% |
| `backbone.features.5.0.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | 0.0192 | 0.7865 | -4.4247 | 1.8873 | 17.2177 | 0.0% |
| `backbone.features.5.0.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.2350 | 1.0671 | -20.2238 | 1.8185 | 23.9159 | 0.0% |
| `backbone.features.5.0.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.4527 | 1.6298 | 0.0002 | 33.2737 | 37.0226 | 0.0% |
| `backbone.features.5.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.0.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | 0.0008 | 0.1069 | -1.1533 | 1.3189 | 10.4770 | 0.0% |
| `backbone.features.5.0.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9911 | 0.7637 | -1.0723 | 2.0473 | 5.5431 | 0.0% |
| `backbone.features.5.0.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0114 | 0.1123 | -1.2056 | 1.1844 | 11.0618 | 0.0% |
| `backbone.features.5.0.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | 0.9946 | 1.1535 | -3.3433 | 3.6400 | 33.3478 | 0.0% |
| `backbone.features.5.0.block.3.0.weight` | `weight` | `[112, 480, 1, 1]` | `float32` | `53,760` | 0.0001 | 0.1075 | -0.7980 | 0.8913 | 24.9307 | 0.0% |
| `backbone.features.5.0.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 4.9947 | 0.7824 | 3.7020 | 7.2261 | 53.4977 | 0.0% |
| `backbone.features.5.0.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | 0.0002 | 0.0123 | -0.0287 | 0.0325 | 0.1299 | 0.0% |
| `backbone.features.5.0.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0536 | 1.0924 | -2.3027 | 3.5505 | 11.5231 | 0.0% |
| `backbone.features.5.0.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 1.7923 | 1.5133 | 0.5745 | 8.5399 | 24.7785 | 0.0% |
| `backbone.features.5.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.1.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0004 | 0.0733 | -0.4149 | 0.5154 | 20.1111 | 0.0% |
| `backbone.features.5.1.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9968 | 0.5770 | -1.4258 | 2.6189 | 29.8512 | 0.0% |
| `backbone.features.5.1.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.3891 | 0.8449 | -2.9364 | 2.7145 | 24.0977 | 0.0% |
| `backbone.features.5.1.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | 0.0002 | 0.0100 | -0.0269 | 0.0294 | 0.2592 | 0.0% |
| `backbone.features.5.1.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 23.7241 | 8.8266 | 8.5746 | 64.8631 | 656.1257 | 0.0% |
| `backbone.features.5.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.1.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0025 | 0.0855 | -0.6248 | 0.7317 | 11.0904 | 0.0% |
| `backbone.features.5.1.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.4894 | 0.5679 | 0.3307 | 3.5512 | 41.3160 | 0.0% |
| `backbone.features.5.1.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.6845 | 0.8794 | -4.1132 | 0.9818 | 28.8745 | 0.0% |
| `backbone.features.5.1.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.0815 | 0.2790 | -3.9803 | 1.0763 | 7.5284 | 0.0% |
| `backbone.features.5.1.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.0844 | 0.1339 | 0.0001 | 1.0862 | 4.1002 | 0.0% |
| `backbone.features.5.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.1.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | 0.0014 | 0.0809 | -0.8210 | 0.8915 | 11.0983 | 0.0% |
| `backbone.features.5.1.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.9108 | 0.3559 | 0.2375 | 1.5899 | 5.1622 | 0.0% |
| `backbone.features.5.1.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | -0.0142 | 0.0919 | -0.9012 | 1.0553 | 12.7505 | 0.0% |
| `backbone.features.5.1.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | -0.1887 | 0.7810 | -2.5999 | 1.8890 | 20.8129 | 0.0% |
| `backbone.features.5.1.block.3.0.weight` | `weight` | `[112, 672, 1, 1]` | `float32` | `75,264` | 0.0002 | 0.0685 | -0.3851 | 0.3863 | 18.7828 | 0.0% |
| `backbone.features.5.1.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 1.8355 | 0.7728 | 0.7195 | 4.9627 | 21.0630 | 0.0% |
| `backbone.features.5.1.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | -0.0360 | 0.5098 | -1.6512 | 1.4828 | 5.3847 | 0.0% |
| `backbone.features.5.1.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0065 | 0.1915 | -0.6562 | 0.6380 | 2.0184 | 0.0% |
| `backbone.features.5.1.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 0.1706 | 0.0621 | 0.0970 | 0.5488 | 1.9199 | 0.0% |
| `backbone.features.5.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.2.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0002 | 0.0722 | -0.4747 | 0.4512 | 19.8202 | 0.0% |
| `backbone.features.5.2.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.0386 | 0.5465 | -1.2499 | 2.7365 | 30.4198 | 0.0% |
| `backbone.features.5.2.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.4819 | 0.8973 | -3.5980 | 2.0512 | 26.3889 | 0.0% |
| `backbone.features.5.2.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.3825 | 0.4489 | -1.8653 | 3.0010 | 15.2821 | 0.0% |
| `backbone.features.5.2.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 27.2027 | 10.1239 | 9.3681 | 76.9155 | 752.3592 | 0.0% |
| `backbone.features.5.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.2.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0024 | 0.0838 | -0.6490 | 0.7078 | 10.8711 | 0.0% |
| `backbone.features.5.2.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.4852 | 0.5929 | 0.2380 | 4.0687 | 41.4520 | 0.0% |
| `backbone.features.5.2.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.7984 | 0.9177 | -5.7596 | 1.1233 | 31.5194 | 0.0% |
| `backbone.features.5.2.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.0879 | 0.2407 | -1.4137 | 1.5822 | 6.6374 | 0.0% |
| `backbone.features.5.2.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.0849 | 0.1615 | 0.0001 | 1.5921 | 4.7269 | 0.0% |
| `backbone.features.5.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.5.2.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | 0.0023 | 0.0778 | -0.7370 | 0.8629 | 10.6744 | 0.0% |
| `backbone.features.5.2.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.7146 | 0.3012 | 0.2185 | 1.6136 | 4.0924 | 0.0% |
| `backbone.features.5.2.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | -0.0162 | 0.0887 | -0.7931 | 0.8748 | 12.3638 | 0.0% |
| `backbone.features.5.2.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | -0.3800 | 0.6777 | -3.1158 | 1.5109 | 20.1308 | 0.0% |
| `backbone.features.5.2.block.3.0.weight` | `weight` | `[112, 672, 1, 1]` | `float32` | `75,264` | 0.0004 | 0.0660 | -0.4263 | 0.3590 | 18.1184 | 0.0% |
| `backbone.features.5.2.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 1.6451 | 0.6612 | 0.4089 | 3.9468 | 18.7517 | 0.0% |
| `backbone.features.5.2.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | -0.0079 | 0.3497 | -1.2721 | 1.0713 | 3.6850 | 0.0% |
| `backbone.features.5.2.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0065 | 0.1417 | -0.3848 | 0.3532 | 1.4942 | 0.0% |
| `backbone.features.5.2.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 0.1045 | 0.0386 | 0.0652 | 0.3562 | 1.1782 | 0.0% |
| `backbone.features.5.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.0.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0010 | 0.1062 | -0.7837 | 0.7815 | 29.1450 | 0.0% |
| `backbone.features.6.0.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9154 | 0.5202 | -0.8437 | 4.7767 | 27.2902 | 0.0% |
| `backbone.features.6.0.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -1.0457 | 0.8107 | -3.2602 | 4.3772 | 34.2904 | 0.0% |
| `backbone.features.6.0.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.8036 | 0.7053 | -3.1062 | 1.4512 | 27.7073 | 0.0% |
| `backbone.features.6.0.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 64.4965 | 22.6293 | 16.5861 | 151.3387 | 1771.7218 | 0.0% |
| `backbone.features.6.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.0.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0076 | 0.1025 | -0.4277 | 0.3599 | 13.3235 | 0.0% |
| `backbone.features.6.0.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9574 | 0.4988 | 0.4544 | 6.3802 | 27.9795 | 0.0% |
| `backbone.features.6.0.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | 1.2561 | 1.2596 | -3.0845 | 4.3710 | 46.0976 | 0.0% |
| `backbone.features.6.0.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.2452 | 0.6236 | -13.1747 | 0.3688 | 17.3602 | 0.0% |
| `backbone.features.6.0.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.1082 | 0.3928 | 0.0000 | 6.8916 | 10.5555 | 0.0% |
| `backbone.features.6.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.0.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | -0.0046 | 0.0339 | -1.0364 | 0.9204 | 4.6953 | 0.0% |
| `backbone.features.6.0.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.7951 | 0.8546 | -1.6579 | 2.2644 | 6.1173 | 0.0% |
| `backbone.features.6.0.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | 0.0070 | 0.0386 | -0.6625 | 0.5959 | 5.3846 | 0.0% |
| `backbone.features.6.0.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | 1.6932 | 0.6748 | -2.0501 | 3.2267 | 47.2454 | 0.0% |
| `backbone.features.6.0.block.3.0.weight` | `weight` | `[192, 672, 1, 1]` | `float32` | `129,024` | -0.0001 | 0.0954 | -0.8486 | 0.6646 | 34.2498 | 0.0% |
| `backbone.features.6.0.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 4.2987 | 0.5859 | 3.3602 | 6.8836 | 60.1126 | 0.0% |
| `backbone.features.6.0.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | 0.0007 | 0.0117 | -0.0296 | 0.0388 | 0.1620 | 0.0% |
| `backbone.features.6.0.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | 0.0999 | 3.1884 | -8.6325 | 7.7083 | 44.0863 | 0.0% |
| `backbone.features.6.0.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 3.2108 | 2.1750 | 1.3339 | 16.0723 | 53.6928 | 0.0% |
| `backbone.features.6.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.1.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0004 | 0.0595 | -0.3460 | 0.3887 | 27.9679 | 0.0% |
| `backbone.features.6.1.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.8311 | 0.5375 | -0.2988 | 2.6140 | 33.5880 | 0.0% |
| `backbone.features.6.1.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.4946 | 0.7937 | -3.2893 | 2.0529 | 31.7312 | 0.0% |
| `backbone.features.6.1.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0003 | 0.0098 | -0.0299 | 0.0286 | 0.3335 | 0.0% |
| `backbone.features.6.1.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 17.6045 | 4.7696 | 7.9542 | 47.1271 | 619.0412 | 0.0% |
| `backbone.features.6.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.1.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0038 | 0.0680 | -0.6135 | 0.5648 | 11.5572 | 0.0% |
| `backbone.features.6.1.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.6281 | 0.4525 | 0.4573 | 3.5529 | 57.3511 | 0.0% |
| `backbone.features.6.1.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8937 | 0.8150 | -4.5068 | 1.0529 | 41.0426 | 0.0% |
| `backbone.features.6.1.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0633 | 0.1269 | -1.0112 | 0.7244 | 4.8131 | 0.0% |
| `backbone.features.6.1.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0286 | 0.0677 | 0.0000 | 1.1279 | 2.4937 | 0.0% |
| `backbone.features.6.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.1.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0004 | 0.0683 | -0.5197 | 0.6601 | 16.0674 | 0.0% |
| `backbone.features.6.1.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.2072 | 0.3712 | -0.5707 | 1.0982 | 2.9215 | 0.0% |
| `backbone.features.6.1.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0171 | 0.0783 | -0.5655 | 0.6758 | 18.8350 | 0.0% |
| `backbone.features.6.1.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3388 | 0.5554 | -3.1214 | 1.1541 | 22.0752 | 0.0% |
| `backbone.features.6.1.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | -0.0000 | 0.0567 | -0.3453 | 0.4128 | 26.6880 | 0.0% |
| `backbone.features.6.1.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.7077 | 0.5446 | 0.8329 | 4.7730 | 24.8305 | 0.0% |
| `backbone.features.6.1.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.0171 | 0.4723 | -1.2982 | 2.6194 | 6.5321 | 0.0% |
| `backbone.features.6.1.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | -0.0125 | 0.1662 | -0.5868 | 0.6514 | 2.3031 | 0.0% |
| `backbone.features.6.1.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.2130 | 0.0684 | 0.1396 | 0.7871 | 3.0991 | 0.0% |
| `backbone.features.6.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.2.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0004 | 0.0594 | -0.3655 | 0.3747 | 27.9358 | 0.0% |
| `backbone.features.6.2.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.9290 | 0.4768 | -0.5217 | 3.1040 | 35.4394 | 0.0% |
| `backbone.features.6.2.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.7633 | 0.8917 | -3.2455 | 2.2839 | 39.8287 | 0.0% |
| `backbone.features.6.2.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.5505 | 0.4919 | -2.1477 | 1.5801 | 25.0539 | 0.0% |
| `backbone.features.6.2.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 22.2298 | 7.1586 | 7.9348 | 112.4317 | 792.6283 | 0.0% |
| `backbone.features.6.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.2.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0085 | 0.0638 | -0.6016 | 0.5270 | 10.9286 | 0.0% |
| `backbone.features.6.2.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.5828 | 0.4449 | 0.2595 | 3.2004 | 55.8028 | 0.0% |
| `backbone.features.6.2.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8877 | 0.7954 | -3.5495 | 1.1720 | 40.4474 | 0.0% |
| `backbone.features.6.2.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0592 | 0.1192 | -1.2578 | 0.8807 | 4.5167 | 0.0% |
| `backbone.features.6.2.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0289 | 0.1031 | 0.0000 | 2.4417 | 3.6344 | 0.0% |
| `backbone.features.6.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.2.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0006 | 0.0675 | -0.5054 | 0.6560 | 15.8806 | 0.0% |
| `backbone.features.6.2.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.3424 | 0.4525 | -0.6966 | 1.7256 | 3.9052 | 0.0% |
| `backbone.features.6.2.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0193 | 0.0769 | -0.7587 | 0.7887 | 18.6411 | 0.0% |
| `backbone.features.6.2.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3863 | 0.5056 | -2.2088 | 1.6331 | 21.5908 | 0.0% |
| `backbone.features.6.2.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | 0.0000 | 0.0544 | -0.3996 | 0.4059 | 25.5761 | 0.0% |
| `backbone.features.6.2.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.6395 | 0.4779 | 0.8007 | 4.1083 | 23.6577 | 0.0% |
| `backbone.features.6.2.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.0073 | 0.4599 | -1.0831 | 2.3863 | 6.3573 | 0.0% |
| `backbone.features.6.2.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | -0.0179 | 0.1572 | -0.3976 | 0.4834 | 2.1871 | 0.0% |
| `backbone.features.6.2.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.1479 | 0.0681 | 0.0856 | 0.7083 | 2.2551 | 0.0% |
| `backbone.features.6.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.3.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0003 | 0.0605 | -0.4210 | 0.3952 | 28.4745 | 0.0% |
| `backbone.features.6.3.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.0075 | 0.4521 | -0.3881 | 2.9898 | 37.4765 | 0.0% |
| `backbone.features.6.3.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.9972 | 0.9246 | -3.7057 | 2.1854 | 46.1458 | 0.0% |
| `backbone.features.6.3.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -1.1928 | 1.0345 | -4.3849 | 7.9144 | 53.5799 | 0.0% |
| `backbone.features.6.3.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 27.6324 | 8.5294 | 9.5178 | 104.9967 | 981.5008 | 0.0% |
| `backbone.features.6.3.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.3.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0125 | 0.0586 | -0.7176 | 0.6008 | 10.1708 | 0.0% |
| `backbone.features.6.3.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.4960 | 0.4399 | 0.2776 | 3.2770 | 52.9225 | 0.0% |
| `backbone.features.6.3.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8503 | 0.8011 | -3.7444 | 1.2722 | 39.6431 | 0.0% |
| `backbone.features.6.3.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0644 | 0.1155 | -1.6642 | 0.5005 | 4.4855 | 0.0% |
| `backbone.features.6.3.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0216 | 0.0668 | 0.0001 | 0.9388 | 2.3812 | 0.0% |
| `backbone.features.6.3.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.6.3.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0005 | 0.0685 | -0.4396 | 0.5805 | 16.1114 | 0.0% |
| `backbone.features.6.3.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.3748 | 0.6060 | -0.4453 | 2.1398 | 4.8989 | 0.0% |
| `backbone.features.6.3.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0213 | 0.0774 | -0.5344 | 0.4602 | 18.8702 | 0.0% |
| `backbone.features.6.3.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.4452 | 0.4924 | -2.1680 | 1.6451 | 22.5242 | 0.0% |
| `backbone.features.6.3.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | 0.0001 | 0.0530 | -0.3311 | 0.3915 | 24.9329 | 0.0% |
| `backbone.features.6.3.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.6682 | 0.4083 | 0.8590 | 3.5216 | 23.7935 | 0.0% |
| `backbone.features.6.3.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | 0.0162 | 0.3762 | -0.8809 | 1.9882 | 5.2041 | 0.0% |
| `backbone.features.6.3.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | 0.0088 | 0.1634 | -0.4506 | 0.9221 | 2.2619 | 0.0% |
| `backbone.features.6.3.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.0980 | 0.0456 | 0.0619 | 0.5287 | 1.4965 | 0.0% |
| `backbone.features.6.3.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.7.0.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | -0.0004 | 0.0814 | -0.5318 | 0.6211 | 38.2782 | 0.0% |
| `backbone.features.7.0.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.3438 | 0.5885 | -1.2094 | 2.9469 | 23.1250 | 0.0% |
| `backbone.features.7.0.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3782 | 0.9013 | -5.0867 | 3.5355 | 33.1631 | 0.0% |
| `backbone.features.7.0.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.7531 | 2.6764 | -9.3976 | 10.1685 | 94.3306 | 0.0% |
| `backbone.features.7.0.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 58.3277 | 19.8066 | 16.9994 | 205.7061 | 2090.6423 | 0.0% |
| `backbone.features.7.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.7.0.block.1.0.weight` | `weight` | `[1152, 1, 3, 3]` | `float32` | `10,368` | 0.0194 | 0.0918 | -0.5593 | 0.4459 | 9.5493 | 0.0% |
| `backbone.features.7.0.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.5312 | 0.5410 | 0.4390 | 4.2089 | 55.1175 | 0.0% |
| `backbone.features.7.0.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -1.0124 | 1.3078 | -7.8788 | 1.3107 | 56.1182 | 0.0% |
| `backbone.features.7.0.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.1513 | 0.2927 | -3.0182 | 0.7019 | 11.1785 | 0.0% |
| `backbone.features.7.0.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0175 | 0.0678 | 0.0000 | 1.2439 | 2.3762 | 0.0% |
| `backbone.features.7.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.7.0.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | -0.0030 | 0.1008 | -0.7025 | 1.1708 | 23.7126 | 0.0% |
| `backbone.features.7.0.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | -0.7837 | 0.7547 | -2.2428 | 2.6078 | 7.4999 | 0.0% |
| `backbone.features.7.0.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0317 | 0.0993 | -0.7453 | 0.9734 | 24.5147 | 0.0% |
| `backbone.features.7.0.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | 0.8811 | 0.7623 | -6.6633 | 5.7548 | 39.5389 | 0.0% |
| `backbone.features.7.0.block.3.0.weight` | `weight` | `[320, 1152, 1, 1]` | `float32` | `368,640` | -0.0003 | 0.0667 | -0.3949 | 0.3629 | 40.4945 | 0.0% |
| `backbone.features.7.0.block.3.1.weight` | `weight` | `[320]` | `float32` | `320` | 2.5830 | 0.0931 | 2.2327 | 2.9169 | 46.2361 | 0.0% |
| `backbone.features.7.0.block.3.1.bias` | `bias` | `[320]` | `float32` | `320` | 0.0000 | 0.0098 | -0.0282 | 0.0295 | 0.1746 | 0.0% |
| `backbone.features.7.0.block.3.1.running_mean` | `running_mean` | `[320]` | `float32` | `320` | -0.0063 | 0.3750 | -1.1720 | 1.0932 | 6.6989 | 0.0% |
| `backbone.features.7.0.block.3.1.running_var` | `running_var` | `[320]` | `float32` | `320` | 1.3352 | 0.3927 | 0.6309 | 3.1064 | 24.8938 | 0.0% |
| `backbone.features.7.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.features.8.0.weight` | `weight` | `[1280, 320, 1, 1]` | `float32` | `409,600` | 0.0007 | 0.0626 | -0.2833 | 0.2947 | 40.0981 | 0.0% |
| `backbone.features.8.1.weight` | `weight` | `[1280]` | `float32` | `1,280` | 2.6217 | 0.2536 | 1.7819 | 3.3965 | 94.2357 | 0.0% |
| `backbone.features.8.1.bias` | `bias` | `[1280]` | `float32` | `1,280` | -2.1704 | 0.4554 | -4.1829 | -0.8203 | 79.3408 | 0.0% |
| `backbone.features.8.1.running_mean` | `running_mean` | `[1280]` | `float32` | `1,280` | -0.0025 | 0.0110 | -0.0464 | 0.0426 | 0.4036 | 0.0% |
| `backbone.features.8.1.running_var` | `running_var` | `[1280]` | `float32` | `1,280` | 13.9728 | 3.7465 | 6.3667 | 30.3235 | 517.5497 | 0.0% |
| `backbone.features.8.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 704928.0000 | 0.0000 | 704928.0000 | 704928.0000 | 704928.0000 | 0.0% |
| `backbone.classifier.1.weight` | `weight` | `[6, 1280]` | `float32` | `7,680` | -0.0022 | 0.0219 | -0.0838 | 0.0532 | 1.9299 | 0.0% |
| `backbone.classifier.1.bias` | `bias` | `[6]` | `float32` | `6` | -0.0082 | 0.0162 | -0.0270 | 0.0195 | 0.0414 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T05:09:42.088562+00:00.</sub>