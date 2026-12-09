# Model Evaluation Matrix: AI4Bharat INCLUDE 263-Sign Video LSTM

> **Model ID:** `include_no_cnn_lstm`  
> **Task:** Isolated Full-Video Dictionary Recognition (263 Concepts)  
> **Architecture:** 5-Layer Bidirectional LSTM (134->256x2->263)  
> **File:** `models\pretrained\include_no_cnn_lstm.pth` (82.95 MB)  
> **Last Modified:** 2026-10-17T17:12:33.023340+00:00  
> **Total Parameters:** `7,245,575` (7,224,832 weights, 20,743 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.001` | Training specification |
| **Optimizer** | `Adam` | Training specification |
| **Loss Function** | `CrossEntropyLoss` | Training specification |
| **Dropout** | `0.2` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.5624** | Production SLA Passed |
| **Vocabulary Size** | **263** | Production SLA Passed |
| **Latency Cpu Ms** | **28.8950** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lstm.weight_ih_l0` | `weight` | `[1024, 134]` | `float32` | `137,216` | 0.0002 | 0.0360 | -0.0805 | 0.0810 | 13.3279 | 0.0% |
| `lstm.weight_hh_l0` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0385 | -0.1093 | 0.1074 | 19.7022 | 0.0% |
| `lstm.bias_ih_l0` | `bias` | `[1024]` | `float32` | `1,024` | 0.0086 | 0.0389 | -0.0844 | 0.0930 | 1.2744 | 0.0% |
| `lstm.bias_hh_l0` | `bias` | `[1024]` | `float32` | `1,024` | 0.0087 | 0.0386 | -0.0768 | 0.0918 | 1.2659 | 0.0% |
| `lstm.weight_ih_l0_reverse` | `weight` | `[1024, 134]` | `float32` | `137,216` | 0.0000 | 0.0360 | -0.0798 | 0.0848 | 13.3377 | 0.0% |
| `lstm.weight_hh_l0_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0001 | 0.0367 | -0.1273 | 0.1232 | 18.8119 | 0.0% |
| `lstm.bias_ih_l0_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0027 | 0.0376 | -0.0852 | 0.0776 | 1.2053 | 0.0% |
| `lstm.bias_hh_l0_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0010 | 0.0385 | -0.0928 | 0.0764 | 1.2310 | 0.0% |
| `lstm.weight_ih_l1` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0001 | 0.0378 | -0.1314 | 0.1358 | 27.3860 | 0.0% |
| `lstm.weight_hh_l1` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0000 | 0.0372 | -0.1134 | 0.1086 | 19.0444 | 0.0% |
| `lstm.bias_ih_l1` | `bias` | `[1024]` | `float32` | `1,024` | 0.0043 | 0.0366 | -0.0683 | 0.0821 | 1.1796 | 0.0% |
| `lstm.bias_hh_l1` | `bias` | `[1024]` | `float32` | `1,024` | 0.0048 | 0.0365 | -0.0664 | 0.0868 | 1.1789 | 0.0% |
| `lstm.weight_ih_l1_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0001 | 0.0375 | -0.1200 | 0.1519 | 27.1357 | 0.0% |
| `lstm.weight_hh_l1_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0372 | -0.1047 | 0.1110 | 19.0265 | 0.0% |
| `lstm.bias_ih_l1_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0036 | 0.0355 | -0.0643 | 0.0840 | 1.1422 | 0.0% |
| `lstm.bias_hh_l1_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0036 | 0.0363 | -0.0666 | 0.0753 | 1.1656 | 0.0% |
| `lstm.weight_ih_l2` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0005 | 0.0381 | -0.1210 | 0.1254 | 27.5703 | 0.0% |
| `lstm.weight_hh_l2` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0001 | 0.0380 | -0.1189 | 0.1138 | 19.4730 | 0.0% |
| `lstm.bias_ih_l2` | `bias` | `[1024]` | `float32` | `1,024` | 0.0083 | 0.0375 | -0.0760 | 0.0856 | 1.2297 | 0.0% |
| `lstm.bias_hh_l2` | `bias` | `[1024]` | `float32` | `1,024` | 0.0084 | 0.0379 | -0.0772 | 0.0910 | 1.2427 | 0.0% |
| `lstm.weight_ih_l2_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0007 | 0.0380 | -0.1300 | 0.1234 | 27.5392 | 0.0% |
| `lstm.weight_hh_l2_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0004 | 0.0380 | -0.1153 | 0.1129 | 19.4789 | 0.0% |
| `lstm.bias_ih_l2_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0098 | 0.0372 | -0.0666 | 0.0890 | 1.2320 | 0.0% |
| `lstm.bias_hh_l2_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0082 | 0.0373 | -0.0690 | 0.0902 | 1.2209 | 0.0% |
| `lstm.weight_ih_l3` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0004 | 0.0389 | -0.1368 | 0.1335 | 28.1605 | 0.0% |
| `lstm.weight_hh_l3` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0004 | 0.0382 | -0.1214 | 0.1229 | 19.5663 | 0.0% |
| `lstm.bias_ih_l3` | `bias` | `[1024]` | `float32` | `1,024` | 0.0129 | 0.0389 | -0.0791 | 0.0986 | 1.3107 | 0.0% |
| `lstm.bias_hh_l3` | `bias` | `[1024]` | `float32` | `1,024` | 0.0138 | 0.0385 | -0.0781 | 0.1239 | 1.3094 | 0.0% |
| `lstm.weight_ih_l3_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | -0.0002 | 0.0384 | -0.1265 | 0.1279 | 27.8352 | 0.0% |
| `lstm.weight_hh_l3_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | 0.0002 | 0.0379 | -0.1157 | 0.1132 | 19.4132 | 0.0% |
| `lstm.bias_ih_l3_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0097 | 0.0361 | -0.0696 | 0.1007 | 1.1948 | 0.0% |
| `lstm.bias_hh_l3_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0063 | 0.0373 | -0.0803 | 0.0956 | 1.2110 | 0.0% |
| `lstm.weight_ih_l4` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0002 | 0.0406 | -0.1544 | 0.1482 | 29.4230 | 0.0% |
| `lstm.weight_hh_l4` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0014 | 0.0381 | -0.1315 | 0.1358 | 19.5303 | 0.0% |
| `lstm.bias_ih_l4` | `bias` | `[1024]` | `float32` | `1,024` | 0.0176 | 0.0427 | -0.0796 | 0.1180 | 1.4789 | 0.0% |
| `lstm.bias_hh_l4` | `bias` | `[1024]` | `float32` | `1,024` | 0.0162 | 0.0409 | -0.0817 | 0.1159 | 1.4073 | 0.0% |
| `lstm.weight_ih_l4_reverse` | `weight` | `[1024, 512]` | `float32` | `524,288` | 0.0003 | 0.0398 | -0.1510 | 0.1435 | 28.7874 | 0.0% |
| `lstm.weight_hh_l4_reverse` | `weight` | `[1024, 256]` | `float32` | `262,144` | -0.0011 | 0.0379 | -0.1539 | 0.1468 | 19.4217 | 0.0% |
| `lstm.bias_ih_l4_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0152 | 0.0383 | -0.0810 | 0.1050 | 1.3183 | 0.0% |
| `lstm.bias_hh_l4_reverse` | `bias` | `[1024]` | `float32` | `1,024` | 0.0147 | 0.0384 | -0.0722 | 0.1023 | 1.3153 | 0.0% |
| `l1.weight` | `weight` | `[263, 512]` | `float32` | `134,656` | -0.0086 | 0.0414 | -0.2422 | 0.2591 | 15.5271 | 0.0% |
| `l1.bias` | `bias` | `[263]` | `float32` | `263` | -0.0016 | 0.0262 | -0.0616 | 0.0508 | 0.4244 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T17:27:58.908217+00:00.</sub>