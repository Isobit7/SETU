# Model Evaluation Matrix: Facial Expression Meaning-Shift Vision Net (EfficientNet-B0)

> **Model ID:** `facial_expression_vision`  
> **Task:** Multimodal RGB Face Crop Meaning-Shift Classification (6-Class)  
> **Architecture:** EfficientNet-B0 Vision Backbone (160x160x3 RGB -> 6)  
> **File:** `models\weights\facial_expression_vision.pth` (15.59 MB)  
> **Last Modified:** 2026-11-30T01:25:28.805000+00:00  
> **Total Parameters:** `4,057,305` (3,984,880 weights, 30,354 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.00035` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Dropout** | `0.25` | Training specification |
| **Epochs** | `10` | Training specification |
| **Img Size** | `160` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.7985** | Production SLA Passed |
| **Val Accuracy** | **0.7898** | Production SLA Passed |
| **Macro F1** | **0.7613** | Production SLA Passed |
| **Rafdb Test Accuracy** | **0.8455** | Production SLA Passed |
| **Affectnet Val Accuracy** | **0.7710** | Production SLA Passed |
| **Multimodal Fusion 600 Accuracy** | **0.8367** | Production SLA Passed |
| **Onnx Size Kb** | **15683.0400** | Production SLA Passed |
| **Latency Cpu Ms** | **24.6020** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rgb_mean` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 0.4490 | 0.0400 | 0.4060 | 0.4850 | 0.7797 | 0.0% |
| `rgb_inv_std` | `parameter` | `[1, 3, 1, 1]` | `float32` | `3` | 4.4252 | 0.0515 | 4.3668 | 4.4643 | 7.6650 | 0.0% |
| `backbone.features.0.0.weight` | `weight` | `[32, 3, 3, 3]` | `float32` | `864` | -0.0007 | 0.4748 | -2.5302 | 2.3649 | 13.9491 | 0.0% |
| `backbone.features.0.1.weight` | `weight` | `[32]` | `float32` | `32` | 2.5144 | 2.3927 | -0.4893 | 10.8178 | 19.4882 | 0.0% |
| `backbone.features.0.1.bias` | `bias` | `[32]` | `float32` | `32` | 1.2922 | 5.1219 | -13.1412 | 10.7470 | 29.4394 | 0.0% |
| `backbone.features.0.1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | 0.0582 | 0.6055 | -1.4683 | 1.6981 | 3.3873 | 0.0% |
| `backbone.features.0.1.running_var` | `running_var` | `[32]` | `float32` | `32` | 8.0907 | 9.6896 | 0.2770 | 46.9443 | 70.7477 | 0.0% |
| `backbone.features.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.1.0.block.0.0.weight` | `weight` | `[32, 1, 3, 3]` | `float32` | `288` | -0.0144 | 0.6984 | -2.4659 | 3.6399 | 11.8339 | 0.0% |
| `backbone.features.1.0.block.0.1.weight` | `weight` | `[32]` | `float32` | `32` | 2.0592 | 1.8278 | -2.2402 | 6.4701 | 15.4678 | 0.0% |
| `backbone.features.1.0.block.0.1.bias` | `bias` | `[32]` | `float32` | `32` | 2.2868 | 3.4686 | -2.4746 | 9.8856 | 23.2446 | 0.0% |
| `backbone.features.1.0.block.0.1.running_mean` | `running_mean` | `[32]` | `float32` | `32` | -0.4520 | 1.7522 | -6.3132 | 3.0518 | 10.0852 | 0.0% |
| `backbone.features.1.0.block.0.1.running_var` | `running_var` | `[32]` | `float32` | `32` | 17.0905 | 48.6155 | 0.0025 | 212.4689 | 287.4267 | 0.0% |
| `backbone.features.1.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.1.0.block.1.fc1.weight` | `weight` | `[8, 32, 1, 1]` | `float32` | `256` | -0.0433 | 0.2053 | -1.1003 | 0.6881 | 3.3505 | 0.0% |
| `backbone.features.1.0.block.1.fc1.bias` | `bias` | `[8]` | `float32` | `8` | -1.1879 | 0.5589 | -1.8099 | -0.1304 | 3.6708 | 0.0% |
| `backbone.features.1.0.block.1.fc2.weight` | `weight` | `[32, 8, 1, 1]` | `float32` | `256` | -0.0365 | 0.2495 | -1.1929 | 0.6650 | 4.0264 | 0.0% |
| `backbone.features.1.0.block.1.fc2.bias` | `bias` | `[32]` | `float32` | `32` | 0.7575 | 1.7853 | -2.1262 | 4.2642 | 10.8241 | 0.0% |
| `backbone.features.1.0.block.2.0.weight` | `weight` | `[16, 32, 1, 1]` | `float32` | `512` | 0.0233 | 0.3998 | -1.2436 | 1.8563 | 9.0527 | 0.0% |
| `backbone.features.1.0.block.2.1.weight` | `weight` | `[16]` | `float32` | `16` | 6.3437 | 0.6617 | 4.9912 | 7.3054 | 25.5037 | 0.0% |
| `backbone.features.1.0.block.2.1.bias` | `bias` | `[16]` | `float32` | `16` | -0.0050 | 0.0124 | -0.0314 | 0.0108 | 0.0522 | 0.0% |
| `backbone.features.1.0.block.2.1.running_mean` | `running_mean` | `[16]` | `float32` | `16` | 2.0998 | 6.5729 | -11.1185 | 12.9639 | 26.8065 | 0.0% |
| `backbone.features.1.0.block.2.1.running_var` | `running_var` | `[16]` | `float32` | `16` | 3.9999 | 2.1524 | 0.9625 | 8.1603 | 18.0411 | 0.0% |
| `backbone.features.1.0.block.2.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.0.block.0.0.weight` | `weight` | `[96, 16, 1, 1]` | `float32` | `1,536` | -0.0061 | 0.3121 | -1.9309 | 1.7743 | 12.2301 | 0.0% |
| `backbone.features.2.0.block.0.1.weight` | `weight` | `[96]` | `float32` | `96` | 3.1524 | 2.8054 | -0.8304 | 10.2319 | 41.2511 | 0.0% |
| `backbone.features.2.0.block.0.1.bias` | `bias` | `[96]` | `float32` | `96` | 1.1930 | 1.7582 | -5.1611 | 5.1703 | 20.7441 | 0.0% |
| `backbone.features.2.0.block.0.1.running_mean` | `running_mean` | `[96]` | `float32` | `96` | 0.0004 | 0.0192 | -0.0560 | 0.0508 | 0.1871 | 0.0% |
| `backbone.features.2.0.block.0.1.running_var` | `running_var` | `[96]` | `float32` | `96` | 63.7519 | 54.5581 | 7.4098 | 256.4598 | 820.3351 | 0.0% |
| `backbone.features.2.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.0.block.1.0.weight` | `weight` | `[96, 1, 3, 3]` | `float32` | `864` | -0.0058 | 0.2789 | -0.8538 | 0.8349 | 8.1944 | 0.0% |
| `backbone.features.2.0.block.1.1.weight` | `weight` | `[96]` | `float32` | `96` | 5.5212 | 2.1568 | 2.0103 | 11.9982 | 58.0377 | 0.0% |
| `backbone.features.2.0.block.1.1.bias` | `bias` | `[96]` | `float32` | `96` | 1.8168 | 2.9341 | -3.0103 | 15.5800 | 33.6861 | 0.0% |
| `backbone.features.2.0.block.1.1.running_mean` | `running_mean` | `[96]` | `float32` | `96` | -0.4203 | 2.8598 | -12.4483 | 7.6387 | 28.1761 | 0.0% |
| `backbone.features.2.0.block.1.1.running_var` | `running_var` | `[96]` | `float32` | `96` | 10.3015 | 17.5169 | 0.0003 | 81.9008 | 198.3371 | 0.0% |
| `backbone.features.2.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.0.block.2.fc1.weight` | `weight` | `[4, 96, 1, 1]` | `float32` | `384` | -0.0105 | 0.1186 | -0.4591 | 0.3156 | 2.3308 | 0.0% |
| `backbone.features.2.0.block.2.fc1.bias` | `bias` | `[4]` | `float32` | `4` | 0.5509 | 0.9306 | -0.1506 | 1.8841 | 1.9525 | 0.0% |
| `backbone.features.2.0.block.2.fc2.weight` | `weight` | `[96, 4, 1, 1]` | `float32` | `384` | 0.0472 | 0.1544 | -1.1243 | 0.3909 | 3.1600 | 0.0% |
| `backbone.features.2.0.block.2.fc2.bias` | `bias` | `[96]` | `float32` | `96` | 1.1259 | 0.7251 | -1.7949 | 3.0671 | 13.1014 | 0.0% |
| `backbone.features.2.0.block.3.0.weight` | `weight` | `[24, 96, 1, 1]` | `float32` | `2,304` | -0.0082 | 0.2927 | -1.7721 | 1.6983 | 14.0513 | 0.0% |
| `backbone.features.2.0.block.3.1.weight` | `weight` | `[24]` | `float32` | `24` | 6.8975 | 1.3640 | 3.4222 | 8.9579 | 34.4182 | 0.0% |
| `backbone.features.2.0.block.3.1.bias` | `bias` | `[24]` | `float32` | `24` | -0.0017 | 0.0135 | -0.0292 | 0.0339 | 0.0654 | 0.0% |
| `backbone.features.2.0.block.3.1.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -2.4549 | 11.8441 | -22.2043 | 23.1890 | 58.0617 | 0.0% |
| `backbone.features.2.0.block.3.1.running_var` | `running_var` | `[24]` | `float32` | `24` | 112.6733 | 90.4565 | 15.9866 | 435.1620 | 702.0552 | 0.0% |
| `backbone.features.2.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.1.block.0.0.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | -0.0058 | 0.2044 | -1.1230 | 1.2652 | 12.0211 | 0.0% |
| `backbone.features.2.1.block.0.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.7436 | 1.3223 | -0.6647 | 7.5880 | 26.2263 | 0.0% |
| `backbone.features.2.1.block.0.1.bias` | `bias` | `[144]` | `float32` | `144` | 0.4848 | 1.9235 | -7.4554 | 4.9358 | 23.7261 | 0.0% |
| `backbone.features.2.1.block.0.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | 0.0015 | 0.0117 | -0.0282 | 0.0299 | 0.1405 | 0.0% |
| `backbone.features.2.1.block.0.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 69.6900 | 70.8210 | 15.9137 | 475.5306 | 1190.2086 | 0.0% |
| `backbone.features.2.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.1.block.1.0.weight` | `weight` | `[144, 1, 3, 3]` | `float32` | `1,296` | 0.0036 | 0.2804 | -1.3913 | 1.3831 | 10.0924 | 0.0% |
| `backbone.features.2.1.block.1.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.8660 | 0.7331 | 0.6058 | 4.3472 | 24.0466 | 0.0% |
| `backbone.features.2.1.block.1.1.bias` | `bias` | `[144]` | `float32` | `144` | 0.0322 | 1.2613 | -3.7165 | 2.5992 | 15.0882 | 0.0% |
| `backbone.features.2.1.block.1.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.1405 | 0.9313 | -4.0929 | 2.3618 | 11.2634 | 0.0% |
| `backbone.features.2.1.block.1.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 0.6673 | 1.0186 | 0.0004 | 6.1718 | 14.5764 | 0.0% |
| `backbone.features.2.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.2.1.block.2.fc1.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0014 | 0.1709 | -0.9609 | 0.9786 | 5.0197 | 0.0% |
| `backbone.features.2.1.block.2.fc1.bias` | `bias` | `[6]` | `float32` | `6` | 1.0969 | 1.3880 | -0.7332 | 2.6036 | 4.1051 | 0.0% |
| `backbone.features.2.1.block.2.fc2.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | -0.0081 | 0.1824 | -0.7316 | 0.7063 | 5.3639 | 0.0% |
| `backbone.features.2.1.block.2.fc2.bias` | `bias` | `[144]` | `float32` | `144` | 0.9931 | 1.0846 | -2.4097 | 3.8813 | 17.6132 | 0.0% |
| `backbone.features.2.1.block.3.0.weight` | `weight` | `[24, 144, 1, 1]` | `float32` | `3,456` | -0.0001 | 0.1888 | -0.9381 | 0.9503 | 11.0950 | 0.0% |
| `backbone.features.2.1.block.3.1.weight` | `weight` | `[24]` | `float32` | `24` | 4.2314 | 2.2811 | -2.5761 | 8.2139 | 23.4392 | 0.0% |
| `backbone.features.2.1.block.3.1.bias` | `bias` | `[24]` | `float32` | `24` | -0.1986 | 2.5125 | -5.2149 | 4.7129 | 12.0886 | 0.0% |
| `backbone.features.2.1.block.3.1.running_mean` | `running_mean` | `[24]` | `float32` | `24` | -0.1188 | 1.8304 | -2.6431 | 4.1306 | 8.7978 | 0.0% |
| `backbone.features.2.1.block.3.1.running_var` | `running_var` | `[24]` | `float32` | `24` | 3.3623 | 1.0648 | 1.3529 | 5.4593 | 17.2453 | 0.0% |
| `backbone.features.2.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.0.block.0.0.weight` | `weight` | `[144, 24, 1, 1]` | `float32` | `3,456` | 0.0000 | 0.2647 | -1.4324 | 1.5983 | 15.5614 | 0.0% |
| `backbone.features.3.0.block.0.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.2814 | 0.9917 | -1.5927 | 6.4155 | 19.4182 | 0.0% |
| `backbone.features.3.0.block.0.1.bias` | `bias` | `[144]` | `float32` | `144` | -0.1184 | 1.3824 | -5.3035 | 4.8987 | 16.5924 | 0.0% |
| `backbone.features.3.0.block.0.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -1.7767 | 2.6287 | -10.7672 | 10.4971 | 37.9826 | 0.0% |
| `backbone.features.3.0.block.0.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 142.5142 | 99.3055 | 20.1609 | 516.6910 | 2082.0398 | 0.0% |
| `backbone.features.3.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.0.block.1.0.weight` | `weight` | `[144, 1, 5, 5]` | `float32` | `3,600` | -0.0042 | 0.1783 | -0.7345 | 0.8062 | 10.6988 | 0.0% |
| `backbone.features.3.0.block.1.1.weight` | `weight` | `[144]` | `float32` | `144` | 1.6771 | 1.3737 | 0.5769 | 11.1838 | 25.9788 | 0.0% |
| `backbone.features.3.0.block.1.1.bias` | `bias` | `[144]` | `float32` | `144` | 1.1376 | 1.4871 | -3.5417 | 4.5901 | 22.4186 | 0.0% |
| `backbone.features.3.0.block.1.1.running_mean` | `running_mean` | `[144]` | `float32` | `144` | -0.4681 | 1.4620 | -7.8133 | 3.3472 | 18.3632 | 0.0% |
| `backbone.features.3.0.block.1.1.running_var` | `running_var` | `[144]` | `float32` | `144` | 1.5557 | 3.4384 | 0.0003 | 25.5522 | 45.1571 | 0.0% |
| `backbone.features.3.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.0.block.2.fc1.weight` | `weight` | `[6, 144, 1, 1]` | `float32` | `864` | -0.0055 | 0.1740 | -1.7958 | 1.0724 | 5.1148 | 0.0% |
| `backbone.features.3.0.block.2.fc1.bias` | `bias` | `[6]` | `float32` | `6` | 0.7993 | 0.5031 | 0.2163 | 1.5449 | 2.2580 | 0.0% |
| `backbone.features.3.0.block.2.fc2.weight` | `weight` | `[144, 6, 1, 1]` | `float32` | `864` | 0.0321 | 0.1492 | -1.3100 | 1.0340 | 4.4830 | 0.0% |
| `backbone.features.3.0.block.2.fc2.bias` | `bias` | `[144]` | `float32` | `144` | 1.4370 | 0.8621 | -1.5822 | 3.4705 | 20.0905 | 0.0% |
| `backbone.features.3.0.block.3.0.weight` | `weight` | `[40, 144, 1, 1]` | `float32` | `5,760` | -0.0015 | 0.2221 | -1.2617 | 1.3561 | 16.8558 | 0.0% |
| `backbone.features.3.0.block.3.1.weight` | `weight` | `[40]` | `float32` | `40` | 6.2959 | 1.0570 | 5.0327 | 9.9771 | 40.3625 | 0.0% |
| `backbone.features.3.0.block.3.1.bias` | `bias` | `[40]` | `float32` | `40` | -0.0011 | 0.0126 | -0.0454 | 0.0207 | 0.0792 | 0.0% |
| `backbone.features.3.0.block.3.1.running_mean` | `running_mean` | `[40]` | `float32` | `40` | -0.1444 | 4.2340 | -9.7286 | 9.8246 | 26.4568 | 0.0% |
| `backbone.features.3.0.block.3.1.running_var` | `running_var` | `[40]` | `float32` | `40` | 9.4494 | 8.7782 | 2.9145 | 50.9508 | 81.0978 | 0.0% |
| `backbone.features.3.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.1.block.0.0.weight` | `weight` | `[240, 40, 1, 1]` | `float32` | `9,600` | 0.0005 | 0.1305 | -0.7284 | 0.6610 | 12.7886 | 0.0% |
| `backbone.features.3.1.block.0.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.1084 | 0.8816 | -1.2744 | 3.6063 | 21.9226 | 0.0% |
| `backbone.features.3.1.block.0.1.bias` | `bias` | `[240]` | `float32` | `240` | 0.2161 | 1.1579 | -4.6898 | 3.8844 | 18.2106 | 0.0% |
| `backbone.features.3.1.block.0.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | 0.0008 | 0.0118 | -0.0344 | 0.0413 | 0.1824 | 0.0% |
| `backbone.features.3.1.block.0.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 38.6845 | 18.6100 | 11.5453 | 117.8357 | 664.7794 | 0.0% |
| `backbone.features.3.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.1.block.1.0.weight` | `weight` | `[240, 1, 5, 5]` | `float32` | `6,000` | -0.0049 | 0.1458 | -1.0686 | 1.1804 | 11.2986 | 0.0% |
| `backbone.features.3.1.block.1.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.5435 | 0.8438 | -0.6081 | 4.6718 | 27.2383 | 0.0% |
| `backbone.features.3.1.block.1.1.bias` | `bias` | `[240]` | `float32` | `240` | -0.6130 | 1.1118 | -4.3850 | 2.0552 | 19.6369 | 0.0% |
| `backbone.features.3.1.block.1.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.2243 | 0.6822 | -3.5808 | 1.8780 | 11.1040 | 0.0% |
| `backbone.features.3.1.block.1.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 0.4631 | 0.7726 | 0.0002 | 4.3443 | 13.9335 | 0.0% |
| `backbone.features.3.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.3.1.block.2.fc1.weight` | `weight` | `[10, 240, 1, 1]` | `float32` | `2,400` | 0.0005 | 0.1284 | -1.0227 | 1.0370 | 6.2881 | 0.0% |
| `backbone.features.3.1.block.2.fc1.bias` | `bias` | `[10]` | `float32` | `10` | 1.1828 | 0.6439 | -0.0783 | 2.4920 | 4.2096 | 0.0% |
| `backbone.features.3.1.block.2.fc2.weight` | `weight` | `[240, 10, 1, 1]` | `float32` | `2,400` | 0.0080 | 0.1472 | -1.0122 | 1.0467 | 7.2180 | 0.0% |
| `backbone.features.3.1.block.2.fc2.bias` | `bias` | `[240]` | `float32` | `240` | -0.0545 | 1.1859 | -3.1357 | 2.9043 | 18.3537 | 0.0% |
| `backbone.features.3.1.block.3.0.weight` | `weight` | `[40, 240, 1, 1]` | `float32` | `9,600` | -0.0002 | 0.1271 | -0.6774 | 0.6759 | 12.4508 | 0.0% |
| `backbone.features.3.1.block.3.1.weight` | `weight` | `[40]` | `float32` | `40` | 2.6845 | 1.3272 | 1.2749 | 6.7209 | 18.8934 | 0.0% |
| `backbone.features.3.1.block.3.1.bias` | `bias` | `[40]` | `float32` | `40` | -0.2382 | 1.3493 | -3.6947 | 2.8308 | 8.5601 | 0.0% |
| `backbone.features.3.1.block.3.1.running_mean` | `running_mean` | `[40]` | `float32` | `40` | -0.0527 | 0.4439 | -0.8499 | 1.0445 | 2.7923 | 0.0% |
| `backbone.features.3.1.block.3.1.running_var` | `running_var` | `[40]` | `float32` | `40` | 0.3900 | 0.1549 | 0.1797 | 1.0028 | 2.6496 | 0.0% |
| `backbone.features.3.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.0.block.0.0.weight` | `weight` | `[240, 40, 1, 1]` | `float32` | `9,600` | -0.0012 | 0.1947 | -0.9850 | 1.0830 | 19.0721 | 0.0% |
| `backbone.features.4.0.block.0.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.1694 | 0.6801 | -1.6067 | 3.0387 | 20.9464 | 0.0% |
| `backbone.features.4.0.block.0.1.bias` | `bias` | `[240]` | `float32` | `240` | -0.3955 | 1.0634 | -3.0646 | 3.8255 | 17.5440 | 0.0% |
| `backbone.features.4.0.block.0.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.8993 | 1.1413 | -6.4258 | 2.3813 | 22.4821 | 0.0% |
| `backbone.features.4.0.block.0.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 129.4634 | 77.3019 | 11.8979 | 741.0747 | 2334.6843 | 0.0% |
| `backbone.features.4.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.0.block.1.0.weight` | `weight` | `[240, 1, 3, 3]` | `float32` | `2,160` | -0.0041 | 0.1794 | -0.5583 | 0.4597 | 8.3399 | 0.0% |
| `backbone.features.4.0.block.1.1.weight` | `weight` | `[240]` | `float32` | `240` | 1.2170 | 0.4715 | 0.3928 | 3.3940 | 20.2138 | 0.0% |
| `backbone.features.4.0.block.1.1.bias` | `bias` | `[240]` | `float32` | `240` | 1.3507 | 1.5378 | -3.8816 | 5.6759 | 31.6709 | 0.0% |
| `backbone.features.4.0.block.1.1.running_mean` | `running_mean` | `[240]` | `float32` | `240` | -0.4165 | 0.7510 | -5.0427 | 0.8646 | 13.2829 | 0.0% |
| `backbone.features.4.0.block.1.1.running_var` | `running_var` | `[240]` | `float32` | `240` | 0.3876 | 0.7073 | 0.0004 | 3.7730 | 12.4740 | 0.0% |
| `backbone.features.4.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.0.block.2.fc1.weight` | `weight` | `[10, 240, 1, 1]` | `float32` | `2,400` | -0.0073 | 0.0782 | -0.4493 | 0.3703 | 3.8460 | 0.0% |
| `backbone.features.4.0.block.2.fc1.bias` | `bias` | `[10]` | `float32` | `10` | -0.0408 | 0.2879 | -0.4049 | 0.3400 | 0.8732 | 0.0% |
| `backbone.features.4.0.block.2.fc2.weight` | `weight` | `[240, 10, 1, 1]` | `float32` | `2,400` | -0.0244 | 0.1085 | -0.8000 | 0.5628 | 5.4457 | 0.0% |
| `backbone.features.4.0.block.2.fc2.bias` | `bias` | `[240]` | `float32` | `240` | 0.7221 | 1.5978 | -1.5611 | 3.3908 | 27.1160 | 0.0% |
| `backbone.features.4.0.block.3.0.weight` | `weight` | `[80, 240, 1, 1]` | `float32` | `19,200` | -0.0007 | 0.1595 | -1.0853 | 0.9359 | 22.0945 | 0.0% |
| `backbone.features.4.0.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 5.4307 | 1.0936 | 2.7367 | 9.2767 | 49.5371 | 0.0% |
| `backbone.features.4.0.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | 0.0001 | 0.0119 | -0.0279 | 0.0255 | 0.1058 | 0.0% |
| `backbone.features.4.0.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.1604 | 2.4560 | -7.7557 | 7.2933 | 21.8763 | 0.0% |
| `backbone.features.4.0.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 1.6530 | 2.0602 | 0.2476 | 14.3995 | 23.5356 | 0.0% |
| `backbone.features.4.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.1.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | -0.0010 | 0.0863 | -0.6289 | 0.5082 | 16.9027 | 0.0% |
| `backbone.features.4.1.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 0.9848 | 0.6449 | -0.7595 | 2.9864 | 25.7819 | 0.0% |
| `backbone.features.4.1.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0098 | 1.3011 | -7.5574 | 2.8596 | 28.4774 | 0.0% |
| `backbone.features.4.1.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | 0.0001 | 0.0087 | -0.0311 | 0.0295 | 0.1913 | 0.0% |
| `backbone.features.4.1.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 25.4672 | 10.3947 | 7.4811 | 88.4445 | 602.5568 | 0.0% |
| `backbone.features.4.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.1.block.1.0.weight` | `weight` | `[480, 1, 3, 3]` | `float32` | `4,320` | -0.0036 | 0.1304 | -0.6698 | 0.6365 | 8.5731 | 0.0% |
| `backbone.features.4.1.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.5034 | 0.7520 | 0.2354 | 5.0470 | 36.8217 | 0.0% |
| `backbone.features.4.1.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.7254 | 0.9457 | -4.1640 | 1.2650 | 26.0956 | 0.0% |
| `backbone.features.4.1.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.0955 | 0.3088 | -2.4929 | 1.4091 | 7.0757 | 0.0% |
| `backbone.features.4.1.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.0869 | 0.1415 | 0.0001 | 1.1296 | 3.6365 | 0.0% |
| `backbone.features.4.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.1.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | 0.0030 | 0.1017 | -1.1470 | 1.4150 | 9.9645 | 0.0% |
| `backbone.features.4.1.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9485 | 0.5894 | -0.2648 | 1.9856 | 4.9592 | 0.0% |
| `backbone.features.4.1.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0137 | 0.1176 | -1.0015 | 1.1922 | 11.5991 | 0.0% |
| `backbone.features.4.1.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | -0.1590 | 0.8743 | -3.4367 | 1.4888 | 19.4493 | 0.0% |
| `backbone.features.4.1.block.3.0.weight` | `weight` | `[80, 480, 1, 1]` | `float32` | `38,400` | -0.0000 | 0.0804 | -0.6850 | 0.4344 | 15.7484 | 0.0% |
| `backbone.features.4.1.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 2.0204 | 0.7243 | 0.9119 | 5.0366 | 19.1835 | 0.0% |
| `backbone.features.4.1.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0744 | 0.7731 | -2.8988 | 1.4496 | 6.9032 | 0.0% |
| `backbone.features.4.1.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.0253 | 0.2347 | -0.6032 | 0.6763 | 2.0983 | 0.0% |
| `backbone.features.4.1.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 0.1265 | 0.0339 | 0.0801 | 0.2914 | 1.1708 | 0.0% |
| `backbone.features.4.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.2.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | 0.0003 | 0.0860 | -0.5421 | 0.6186 | 16.8487 | 0.0% |
| `backbone.features.4.2.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 0.9319 | 0.6204 | -1.0686 | 2.7678 | 24.5189 | 0.0% |
| `backbone.features.4.2.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0096 | 1.1316 | -6.2755 | 3.5334 | 24.7676 | 0.0% |
| `backbone.features.4.2.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.3056 | 0.6166 | -2.4131 | 1.7977 | 15.0639 | 0.0% |
| `backbone.features.4.2.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 31.0997 | 16.0930 | 5.2262 | 104.8912 | 767.0097 | 0.0% |
| `backbone.features.4.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.2.block.1.0.weight` | `weight` | `[480, 1, 3, 3]` | `float32` | `4,320` | -0.0044 | 0.1239 | -0.6164 | 0.6015 | 8.1492 | 0.0% |
| `backbone.features.4.2.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.3070 | 0.7126 | 0.1754 | 5.5855 | 32.6077 | 0.0% |
| `backbone.features.4.2.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.6966 | 0.9420 | -3.7568 | 1.1713 | 25.6512 | 0.0% |
| `backbone.features.4.2.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.0942 | 0.3214 | -1.4779 | 2.4432 | 7.3309 | 0.0% |
| `backbone.features.4.2.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.0752 | 0.1379 | 0.0001 | 1.3561 | 3.4390 | 0.0% |
| `backbone.features.4.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.4.2.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | 0.0024 | 0.0935 | -1.3250 | 1.3150 | 9.1650 | 0.0% |
| `backbone.features.4.2.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9039 | 0.4453 | 0.0137 | 2.0514 | 4.4842 | 0.0% |
| `backbone.features.4.2.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0118 | 0.1101 | -0.8094 | 1.1358 | 10.8473 | 0.0% |
| `backbone.features.4.2.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | -0.3272 | 0.9567 | -3.9414 | 1.5598 | 22.1303 | 0.0% |
| `backbone.features.4.2.block.3.0.weight` | `weight` | `[80, 480, 1, 1]` | `float32` | `38,400` | -0.0009 | 0.0770 | -0.4720 | 0.5017 | 15.0916 | 0.0% |
| `backbone.features.4.2.block.3.1.weight` | `weight` | `[80]` | `float32` | `80` | 1.8412 | 0.6084 | 0.8351 | 4.4764 | 17.3329 | 0.0% |
| `backbone.features.4.2.block.3.1.bias` | `bias` | `[80]` | `float32` | `80` | -0.0837 | 0.6566 | -2.0247 | 1.5289 | 5.8838 | 0.0% |
| `backbone.features.4.2.block.3.1.running_mean` | `running_mean` | `[80]` | `float32` | `80` | -0.0109 | 0.1748 | -0.3621 | 0.4401 | 1.5568 | 0.0% |
| `backbone.features.4.2.block.3.1.running_var` | `running_var` | `[80]` | `float32` | `80` | 0.0679 | 0.0194 | 0.0406 | 0.1407 | 0.6316 | 0.0% |
| `backbone.features.4.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.0.block.0.0.weight` | `weight` | `[480, 80, 1, 1]` | `float32` | `38,400` | 0.0032 | 0.1189 | -0.7900 | 0.8905 | 23.3146 | 0.0% |
| `backbone.features.5.0.block.0.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.0678 | 0.8368 | -1.1515 | 4.6606 | 29.7099 | 0.0% |
| `backbone.features.5.0.block.0.1.bias` | `bias` | `[480]` | `float32` | `480` | -0.0040 | 1.0040 | -3.9339 | 6.2906 | 21.9733 | 0.0% |
| `backbone.features.5.0.block.0.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.8840 | 1.1018 | -5.5732 | 3.1565 | 30.9286 | 0.0% |
| `backbone.features.5.0.block.0.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 69.5074 | 30.4165 | 17.0981 | 223.5865 | 1661.9758 | 0.0% |
| `backbone.features.5.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.0.block.1.0.weight` | `weight` | `[480, 1, 5, 5]` | `float32` | `12,000` | -0.0103 | 0.1491 | -1.2047 | 1.2285 | 16.3745 | 0.0% |
| `backbone.features.5.0.block.1.1.weight` | `weight` | `[480]` | `float32` | `480` | 1.1495 | 0.5926 | 0.1891 | 4.6995 | 28.3269 | 0.0% |
| `backbone.features.5.0.block.1.1.bias` | `bias` | `[480]` | `float32` | `480` | 0.0180 | 0.7860 | -4.4363 | 1.8757 | 17.2064 | 0.0% |
| `backbone.features.5.0.block.1.1.running_mean` | `running_mean` | `[480]` | `float32` | `480` | -0.2386 | 1.0644 | -20.1309 | 1.9926 | 23.8758 | 0.0% |
| `backbone.features.5.0.block.1.1.running_var` | `running_var` | `[480]` | `float32` | `480` | 0.4511 | 1.6310 | 0.0002 | 33.3492 | 37.0381 | 0.0% |
| `backbone.features.5.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.0.block.2.fc1.weight` | `weight` | `[20, 480, 1, 1]` | `float32` | `9,600` | -0.0000 | 0.1069 | -1.1264 | 1.3059 | 10.4726 | 0.0% |
| `backbone.features.5.0.block.2.fc1.bias` | `bias` | `[20]` | `float32` | `20` | 0.9902 | 0.7638 | -1.0767 | 2.0451 | 5.5402 | 0.0% |
| `backbone.features.5.0.block.2.fc2.weight` | `weight` | `[480, 20, 1, 1]` | `float32` | `9,600` | -0.0111 | 0.1121 | -1.1845 | 1.2059 | 11.0406 | 0.0% |
| `backbone.features.5.0.block.2.fc2.bias` | `bias` | `[480]` | `float32` | `480` | 0.9953 | 1.1541 | -3.3463 | 3.6315 | 33.3702 | 0.0% |
| `backbone.features.5.0.block.3.0.weight` | `weight` | `[112, 480, 1, 1]` | `float32` | `53,760` | 0.0001 | 0.1075 | -0.7927 | 0.9153 | 24.9306 | 0.0% |
| `backbone.features.5.0.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 4.9926 | 0.7824 | 3.6751 | 7.2299 | 53.4758 | 0.0% |
| `backbone.features.5.0.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | 0.0013 | 0.0140 | -0.0426 | 0.0376 | 0.1480 | 0.0% |
| `backbone.features.5.0.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0531 | 1.0961 | -2.2634 | 3.5121 | 11.5619 | 0.0% |
| `backbone.features.5.0.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 1.7626 | 1.4523 | 0.6313 | 8.5318 | 24.1262 | 0.0% |
| `backbone.features.5.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.1.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0004 | 0.0733 | -0.4204 | 0.5162 | 20.1059 | 0.0% |
| `backbone.features.5.1.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9970 | 0.5770 | -1.3967 | 2.6180 | 29.8562 | 0.0% |
| `backbone.features.5.1.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.3887 | 0.8460 | -2.9317 | 2.6984 | 24.1201 | 0.0% |
| `backbone.features.5.1.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | 0.0008 | 0.0114 | -0.0422 | 0.0355 | 0.2960 | 0.0% |
| `backbone.features.5.1.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 23.5068 | 8.6884 | 8.8306 | 70.1820 | 649.5988 | 0.0% |
| `backbone.features.5.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.1.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0027 | 0.0855 | -0.6520 | 0.7390 | 11.0856 | 0.0% |
| `backbone.features.5.1.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.4899 | 0.5680 | 0.3429 | 3.5518 | 41.3298 | 0.0% |
| `backbone.features.5.1.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.6838 | 0.8793 | -4.1211 | 0.9792 | 28.8613 | 0.0% |
| `backbone.features.5.1.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.0801 | 0.2782 | -3.9446 | 1.0215 | 7.4995 | 0.0% |
| `backbone.features.5.1.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.0827 | 0.1284 | 0.0001 | 0.9434 | 3.9573 | 0.0% |
| `backbone.features.5.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.1.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | 0.0014 | 0.0810 | -0.8249 | 0.9092 | 11.1123 | 0.0% |
| `backbone.features.5.1.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.9108 | 0.3559 | 0.2394 | 1.5938 | 5.1620 | 0.0% |
| `backbone.features.5.1.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | -0.0143 | 0.0919 | -0.9104 | 1.0573 | 12.7632 | 0.0% |
| `backbone.features.5.1.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | -0.1888 | 0.7805 | -2.5806 | 1.8791 | 20.8017 | 0.0% |
| `backbone.features.5.1.block.3.0.weight` | `weight` | `[112, 672, 1, 1]` | `float32` | `75,264` | 0.0003 | 0.0685 | -0.3905 | 0.3985 | 18.7797 | 0.0% |
| `backbone.features.5.1.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 1.8397 | 0.7731 | 0.7094 | 4.9808 | 21.1051 | 0.0% |
| `backbone.features.5.1.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | -0.0359 | 0.5101 | -1.6700 | 1.4878 | 5.3873 | 0.0% |
| `backbone.features.5.1.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0007 | 0.1868 | -0.7042 | 0.5815 | 1.9680 | 0.0% |
| `backbone.features.5.1.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 0.1659 | 0.0560 | 0.0889 | 0.5355 | 1.8524 | 0.0% |
| `backbone.features.5.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.2.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0002 | 0.0722 | -0.4687 | 0.4450 | 19.8201 | 0.0% |
| `backbone.features.5.2.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.0383 | 0.5464 | -1.2063 | 2.7343 | 30.4104 | 0.0% |
| `backbone.features.5.2.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.4822 | 0.8980 | -3.5979 | 2.0673 | 26.4061 | 0.0% |
| `backbone.features.5.2.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.3806 | 0.4456 | -1.7451 | 2.9379 | 15.1849 | 0.0% |
| `backbone.features.5.2.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 25.6932 | 9.1938 | 9.3992 | 70.9837 | 707.3405 | 0.0% |
| `backbone.features.5.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.2.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0024 | 0.0838 | -0.6549 | 0.6980 | 10.8596 | 0.0% |
| `backbone.features.5.2.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 1.4856 | 0.5930 | 0.2452 | 4.0790 | 41.4616 | 0.0% |
| `backbone.features.5.2.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | -0.7989 | 0.9173 | -5.7794 | 1.1390 | 31.5198 | 0.0% |
| `backbone.features.5.2.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.0864 | 0.2383 | -1.4696 | 1.5641 | 6.5674 | 0.0% |
| `backbone.features.5.2.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.0821 | 0.1530 | 0.0001 | 1.5631 | 4.4982 | 0.0% |
| `backbone.features.5.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.5.2.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | 0.0020 | 0.0778 | -0.7412 | 0.8569 | 10.6803 | 0.0% |
| `backbone.features.5.2.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.7144 | 0.3021 | 0.2154 | 1.6204 | 4.0930 | 0.0% |
| `backbone.features.5.2.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | -0.0162 | 0.0887 | -0.7839 | 0.8611 | 12.3685 | 0.0% |
| `backbone.features.5.2.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | -0.3799 | 0.6781 | -3.1381 | 1.4941 | 20.1380 | 0.0% |
| `backbone.features.5.2.block.3.0.weight` | `weight` | `[112, 672, 1, 1]` | `float32` | `75,264` | 0.0002 | 0.0660 | -0.4113 | 0.3836 | 18.1199 | 0.0% |
| `backbone.features.5.2.block.3.1.weight` | `weight` | `[112]` | `float32` | `112` | 1.6496 | 0.6606 | 0.4270 | 3.9442 | 18.7941 | 0.0% |
| `backbone.features.5.2.block.3.1.bias` | `bias` | `[112]` | `float32` | `112` | -0.0066 | 0.3486 | -1.2769 | 1.0717 | 3.6730 | 0.0% |
| `backbone.features.5.2.block.3.1.running_mean` | `running_mean` | `[112]` | `float32` | `112` | 0.0014 | 0.1500 | -0.3929 | 0.2948 | 1.5800 | 0.0% |
| `backbone.features.5.2.block.3.1.running_var` | `running_var` | `[112]` | `float32` | `112` | 0.0983 | 0.0398 | 0.0549 | 0.3786 | 1.1215 | 0.0% |
| `backbone.features.5.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.0.block.0.0.weight` | `weight` | `[672, 112, 1, 1]` | `float32` | `75,264` | -0.0010 | 0.1062 | -0.7654 | 0.7896 | 29.1347 | 0.0% |
| `backbone.features.6.0.block.0.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9158 | 0.5217 | -0.8164 | 4.7683 | 27.3181 | 0.0% |
| `backbone.features.6.0.block.0.1.bias` | `bias` | `[672]` | `float32` | `672` | -1.0466 | 0.8112 | -3.2637 | 4.3556 | 34.3177 | 0.0% |
| `backbone.features.6.0.block.0.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.8019 | 0.7013 | -3.2256 | 1.5050 | 27.6066 | 0.0% |
| `backbone.features.6.0.block.0.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 61.4789 | 21.7053 | 14.5249 | 167.9312 | 1689.9854 | 0.0% |
| `backbone.features.6.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.0.block.1.0.weight` | `weight` | `[672, 1, 5, 5]` | `float32` | `16,800` | 0.0079 | 0.1024 | -0.4267 | 0.3488 | 13.3174 | 0.0% |
| `backbone.features.6.0.block.1.1.weight` | `weight` | `[672]` | `float32` | `672` | 0.9577 | 0.4987 | 0.4593 | 6.4009 | 27.9871 | 0.0% |
| `backbone.features.6.0.block.1.1.bias` | `bias` | `[672]` | `float32` | `672` | 1.2555 | 1.2605 | -3.0836 | 4.3363 | 46.1020 | 0.0% |
| `backbone.features.6.0.block.1.1.running_mean` | `running_mean` | `[672]` | `float32` | `672` | -0.2453 | 0.6254 | -13.1589 | 0.3674 | 17.4035 | 0.0% |
| `backbone.features.6.0.block.1.1.running_var` | `running_var` | `[672]` | `float32` | `672` | 0.1044 | 0.3772 | 0.0001 | 7.1216 | 10.1398 | 0.0% |
| `backbone.features.6.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.0.block.2.fc1.weight` | `weight` | `[28, 672, 1, 1]` | `float32` | `18,816` | -0.0037 | 0.0340 | -1.0525 | 0.9163 | 4.6875 | 0.0% |
| `backbone.features.6.0.block.2.fc1.bias` | `bias` | `[28]` | `float32` | `28` | 0.7962 | 0.8549 | -1.6578 | 2.2678 | 6.1222 | 0.0% |
| `backbone.features.6.0.block.2.fc2.weight` | `weight` | `[672, 28, 1, 1]` | `float32` | `18,816` | 0.0065 | 0.0390 | -0.6442 | 0.6067 | 5.4293 | 0.0% |
| `backbone.features.6.0.block.2.fc2.bias` | `bias` | `[672]` | `float32` | `672` | 1.6941 | 0.6748 | -2.0329 | 3.2093 | 47.2678 | 0.0% |
| `backbone.features.6.0.block.3.0.weight` | `weight` | `[192, 672, 1, 1]` | `float32` | `129,024` | -0.0001 | 0.0953 | -0.8523 | 0.6629 | 34.2437 | 0.0% |
| `backbone.features.6.0.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 4.2952 | 0.5863 | 3.3796 | 6.8801 | 60.0647 | 0.0% |
| `backbone.features.6.0.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | 0.0017 | 0.0118 | -0.0257 | 0.0272 | 0.1641 | 0.0% |
| `backbone.features.6.0.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | 0.0962 | 3.1561 | -7.2742 | 6.8268 | 43.6387 | 0.0% |
| `backbone.features.6.0.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 3.1807 | 2.3439 | 1.2768 | 19.2861 | 54.6969 | 0.0% |
| `backbone.features.6.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.1.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0004 | 0.0594 | -0.3487 | 0.3816 | 27.9300 | 0.0% |
| `backbone.features.6.1.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.8310 | 0.5371 | -0.2911 | 2.6268 | 33.5802 | 0.0% |
| `backbone.features.6.1.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.4950 | 0.7937 | -3.3009 | 2.0357 | 31.7397 | 0.0% |
| `backbone.features.6.1.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0009 | 0.0096 | -0.0295 | 0.0243 | 0.3280 | 0.0% |
| `backbone.features.6.1.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 17.3813 | 4.5029 | 7.3491 | 44.7826 | 609.4001 | 0.0% |
| `backbone.features.6.1.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.1.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0039 | 0.0680 | -0.5924 | 0.5877 | 11.5535 | 0.0% |
| `backbone.features.6.1.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.6280 | 0.4530 | 0.4664 | 3.5476 | 57.3521 | 0.0% |
| `backbone.features.6.1.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8938 | 0.8148 | -4.5061 | 1.0438 | 41.0420 | 0.0% |
| `backbone.features.6.1.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0619 | 0.1255 | -1.0991 | 0.7158 | 4.7478 | 0.0% |
| `backbone.features.6.1.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0285 | 0.0675 | 0.0001 | 1.2927 | 2.4860 | 0.0% |
| `backbone.features.6.1.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.1.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0004 | 0.0684 | -0.5164 | 0.6518 | 16.0885 | 0.0% |
| `backbone.features.6.1.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.2080 | 0.3706 | -0.5737 | 1.0937 | 2.9207 | 0.0% |
| `backbone.features.6.1.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0173 | 0.0782 | -0.5425 | 0.6772 | 18.8400 | 0.0% |
| `backbone.features.6.1.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3393 | 0.5553 | -3.1344 | 1.1547 | 22.0800 | 0.0% |
| `backbone.features.6.1.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | -0.0000 | 0.0566 | -0.3318 | 0.4310 | 26.6299 | 0.0% |
| `backbone.features.6.1.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.7100 | 0.5442 | 0.8482 | 4.7782 | 24.8601 | 0.0% |
| `backbone.features.6.1.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.0179 | 0.4718 | -1.3139 | 2.6199 | 6.5247 | 0.0% |
| `backbone.features.6.1.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | -0.0118 | 0.1681 | -0.5607 | 0.6307 | 2.3293 | 0.0% |
| `backbone.features.6.1.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.2092 | 0.0741 | 0.1306 | 0.7472 | 3.0744 | 0.0% |
| `backbone.features.6.1.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.2.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0004 | 0.0593 | -0.3592 | 0.3678 | 27.9129 | 0.0% |
| `backbone.features.6.2.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.9292 | 0.4774 | -0.5363 | 3.1108 | 35.4544 | 0.0% |
| `backbone.features.6.2.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.7626 | 0.8918 | -3.2488 | 2.2867 | 39.8159 | 0.0% |
| `backbone.features.6.2.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.5391 | 0.4858 | -2.0957 | 1.6030 | 24.6256 | 0.0% |
| `backbone.features.6.2.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 21.2000 | 6.0675 | 8.2132 | 75.1575 | 748.4164 | 0.0% |
| `backbone.features.6.2.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.2.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0088 | 0.0637 | -0.6011 | 0.5350 | 10.9148 | 0.0% |
| `backbone.features.6.2.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.5829 | 0.4451 | 0.2732 | 3.2070 | 55.8075 | 0.0% |
| `backbone.features.6.2.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8877 | 0.7951 | -3.5511 | 1.1800 | 40.4395 | 0.0% |
| `backbone.features.6.2.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0600 | 0.1200 | -1.0537 | 0.8641 | 4.5530 | 0.0% |
| `backbone.features.6.2.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0288 | 0.1185 | 0.0001 | 3.2228 | 4.1373 | 0.0% |
| `backbone.features.6.2.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.2.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0005 | 0.0676 | -0.4748 | 0.6516 | 15.8954 | 0.0% |
| `backbone.features.6.2.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.3426 | 0.4520 | -0.6766 | 1.7286 | 3.9035 | 0.0% |
| `backbone.features.6.2.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0193 | 0.0769 | -0.7663 | 0.8125 | 18.6460 | 0.0% |
| `backbone.features.6.2.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3865 | 0.5057 | -2.2123 | 1.6353 | 21.5971 | 0.0% |
| `backbone.features.6.2.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | 0.0001 | 0.0543 | -0.3998 | 0.4023 | 25.5205 | 0.0% |
| `backbone.features.6.2.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.6432 | 0.4799 | 0.8034 | 4.1125 | 23.7154 | 0.0% |
| `backbone.features.6.2.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | -0.0073 | 0.4597 | -1.1144 | 2.3763 | 6.3535 | 0.0% |
| `backbone.features.6.2.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | -0.0143 | 0.1422 | -0.3303 | 0.4284 | 1.9746 | 0.0% |
| `backbone.features.6.2.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.1417 | 0.0472 | 0.0911 | 0.5463 | 2.0695 | 0.0% |
| `backbone.features.6.2.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.3.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | 0.0003 | 0.0605 | -0.4077 | 0.3666 | 28.4415 | 0.0% |
| `backbone.features.6.3.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.0069 | 0.4516 | -0.4003 | 2.9896 | 37.4523 | 0.0% |
| `backbone.features.6.3.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.9984 | 0.9241 | -3.7086 | 2.1868 | 46.1669 | 0.0% |
| `backbone.features.6.3.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -1.2053 | 1.0057 | -4.4891 | 7.7393 | 53.2707 | 0.0% |
| `backbone.features.6.3.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 25.9767 | 7.1610 | 11.1142 | 91.4555 | 914.5381 | 0.0% |
| `backbone.features.6.3.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.3.block.1.0.weight` | `weight` | `[1152, 1, 5, 5]` | `float32` | `28,800` | 0.0130 | 0.0584 | -0.7240 | 0.5930 | 10.1566 | 0.0% |
| `backbone.features.6.3.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.4954 | 0.4397 | 0.2706 | 3.2731 | 52.9014 | 0.0% |
| `backbone.features.6.3.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.8514 | 0.8009 | -3.7268 | 1.2729 | 39.6672 | 0.0% |
| `backbone.features.6.3.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.0645 | 0.1137 | -1.5543 | 0.4709 | 4.4351 | 0.0% |
| `backbone.features.6.3.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0215 | 0.0682 | 0.0001 | 1.0720 | 2.4254 | 0.0% |
| `backbone.features.6.3.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.6.3.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | 0.0006 | 0.0684 | -0.4383 | 0.5694 | 16.0833 | 0.0% |
| `backbone.features.6.3.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | 0.3743 | 0.6049 | -0.4504 | 2.1357 | 4.8913 | 0.0% |
| `backbone.features.6.3.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0214 | 0.0773 | -0.5596 | 0.4565 | 18.8616 | 0.0% |
| `backbone.features.6.3.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.4453 | 0.4926 | -2.1682 | 1.6300 | 22.5329 | 0.0% |
| `backbone.features.6.3.block.3.0.weight` | `weight` | `[192, 1152, 1, 1]` | `float32` | `221,184` | 0.0002 | 0.0529 | -0.3506 | 0.3787 | 24.8716 | 0.0% |
| `backbone.features.6.3.block.3.1.weight` | `weight` | `[192]` | `float32` | `192` | 1.6731 | 0.4072 | 0.8747 | 3.5317 | 23.8567 | 0.0% |
| `backbone.features.6.3.block.3.1.bias` | `bias` | `[192]` | `float32` | `192` | 0.0158 | 0.3757 | -0.8995 | 1.9829 | 5.1970 | 0.0% |
| `backbone.features.6.3.block.3.1.running_mean` | `running_mean` | `[192]` | `float32` | `192` | 0.0084 | 0.1475 | -0.3375 | 0.7827 | 2.0413 | 0.0% |
| `backbone.features.6.3.block.3.1.running_var` | `running_var` | `[192]` | `float32` | `192` | 0.0971 | 0.0325 | 0.0620 | 0.4145 | 1.4186 | 0.0% |
| `backbone.features.6.3.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.7.0.block.0.0.weight` | `weight` | `[1152, 192, 1, 1]` | `float32` | `221,184` | -0.0004 | 0.0813 | -0.5265 | 0.6284 | 38.2121 | 0.0% |
| `backbone.features.7.0.block.0.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 0.3440 | 0.5884 | -1.2073 | 2.9410 | 23.1265 | 0.0% |
| `backbone.features.7.0.block.0.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -0.3783 | 0.9018 | -5.0886 | 3.5262 | 33.1794 | 0.0% |
| `backbone.features.7.0.block.0.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.7581 | 2.6709 | -9.5078 | 9.9755 | 94.1973 | 0.0% |
| `backbone.features.7.0.block.0.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 53.1113 | 14.6663 | 16.2338 | 117.5692 | 1870.0673 | 0.0% |
| `backbone.features.7.0.block.0.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.7.0.block.1.0.weight` | `weight` | `[1152, 1, 3, 3]` | `float32` | `10,368` | 0.0196 | 0.0915 | -0.5541 | 0.4444 | 9.5260 | 0.0% |
| `backbone.features.7.0.block.1.1.weight` | `weight` | `[1152]` | `float32` | `1,152` | 1.5312 | 0.5411 | 0.4284 | 4.2047 | 55.1186 | 0.0% |
| `backbone.features.7.0.block.1.1.bias` | `bias` | `[1152]` | `float32` | `1,152` | -1.0125 | 1.3075 | -7.8860 | 1.3031 | 56.1132 | 0.0% |
| `backbone.features.7.0.block.1.1.running_mean` | `running_mean` | `[1152]` | `float32` | `1,152` | -0.1518 | 0.2945 | -3.0518 | 0.6737 | 11.2412 | 0.0% |
| `backbone.features.7.0.block.1.1.running_var` | `running_var` | `[1152]` | `float32` | `1,152` | 0.0180 | 0.0669 | 0.0000 | 1.1343 | 2.3491 | 0.0% |
| `backbone.features.7.0.block.1.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.7.0.block.2.fc1.weight` | `weight` | `[48, 1152, 1, 1]` | `float32` | `55,296` | -0.0023 | 0.1008 | -0.6962 | 1.1748 | 23.7059 | 0.0% |
| `backbone.features.7.0.block.2.fc1.bias` | `bias` | `[48]` | `float32` | `48` | -0.7818 | 0.7549 | -2.2491 | 2.6154 | 7.4914 | 0.0% |
| `backbone.features.7.0.block.2.fc2.weight` | `weight` | `[1152, 48, 1, 1]` | `float32` | `55,296` | -0.0322 | 0.0991 | -0.7636 | 0.9640 | 24.4965 | 0.0% |
| `backbone.features.7.0.block.2.fc2.bias` | `bias` | `[1152]` | `float32` | `1,152` | 0.8804 | 0.7620 | -6.6537 | 5.7919 | 39.5128 | 0.0% |
| `backbone.features.7.0.block.3.0.weight` | `weight` | `[320, 1152, 1, 1]` | `float32` | `368,640` | -0.0003 | 0.0665 | -0.3906 | 0.3548 | 40.3768 | 0.0% |
| `backbone.features.7.0.block.3.1.weight` | `weight` | `[320]` | `float32` | `320` | 2.5830 | 0.0931 | 2.2495 | 2.9427 | 46.2368 | 0.0% |
| `backbone.features.7.0.block.3.1.bias` | `bias` | `[320]` | `float32` | `320` | 0.0003 | 0.0092 | -0.0246 | 0.0257 | 0.1649 | 0.0% |
| `backbone.features.7.0.block.3.1.running_mean` | `running_mean` | `[320]` | `float32` | `320` | 0.0044 | 0.3483 | -0.9125 | 0.9272 | 6.2214 | 0.0% |
| `backbone.features.7.0.block.3.1.running_var` | `running_var` | `[320]` | `float32` | `320` | 0.8920 | 0.2425 | 0.5452 | 2.1943 | 16.5341 | 0.0% |
| `backbone.features.7.0.block.3.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.features.8.0.weight` | `weight` | `[1280, 320, 1, 1]` | `float32` | `409,600` | 0.0007 | 0.0625 | -0.2792 | 0.2856 | 39.9825 | 0.0% |
| `backbone.features.8.1.weight` | `weight` | `[1280]` | `float32` | `1,280` | 2.6201 | 0.2543 | 1.7653 | 3.3988 | 94.1803 | 0.0% |
| `backbone.features.8.1.bias` | `bias` | `[1280]` | `float32` | `1,280` | -2.1729 | 0.4547 | -4.1898 | -0.8364 | 79.4216 | 0.0% |
| `backbone.features.8.1.running_mean` | `running_mean` | `[1280]` | `float32` | `1,280` | -0.0048 | 0.0104 | -0.0379 | 0.0331 | 0.4108 | 0.0% |
| `backbone.features.8.1.running_var` | `running_var` | `[1280]` | `float32` | `1,280` | 13.0223 | 3.4786 | 4.5679 | 29.2780 | 482.2228 | 0.0% |
| `backbone.features.8.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 705240.0000 | 0.0000 | 705240.0000 | 705240.0000 | 705240.0000 | 0.0% |
| `backbone.classifier.1.weight` | `weight` | `[6, 1280]` | `float32` | `7,680` | -0.0014 | 0.0199 | -0.0642 | 0.0487 | 1.7462 | 0.0% |
| `backbone.classifier.1.bias` | `bias` | `[6]` | `float32` | `6` | 0.0098 | 0.0170 | -0.0208 | 0.0224 | 0.0449 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.895272+00:00.</sub>