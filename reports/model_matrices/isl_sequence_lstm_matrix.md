# Model Evaluation Matrix: Dynamic ISL Sequence BiLSTM + Attention

> **Model ID:** `isl_sequence_lstm`  
> **Task:** Continuous Phrase & Greeting Recognition  
> **Architecture:** 2-Layer Bidirectional LSTM + Multi-Head Attention  
> **File:** `models\weights\isl_sequence_lstm.pth` (3.50 MB)  
> **Last Modified:** 2026-12-09T04:50:00.315336+00:00  
> **Total Parameters:** `914,093` (909,180 weights, 4,913 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.001` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Loss Function** | `CrossEntropyLoss` | Training specification |
| **Epochs** | `60` | Training specification |
| **Batch Size** | `16` | Training specification |
| **Weight Decay** | `0.001` | Training specification |
| **Dropout** | `0.3` | Training specification |
| **Scheduler** | `CosineAnnealingLR` | Training specification |
| **Device** | `cuda (NVIDIA GeForce RTX 3050 6GB Laptop GPU)` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.9850** | Production SLA Passed |
| **Fine Tuned Accuracy** | **1.0000** | Production SLA Passed |
| **Macro F1** | **0.9093** | Production SLA Passed |
| **Latency Cuda Ms** | **4.2000** | Production SLA Passed |
| **Top3 Accuracy** | **1.0000** | Production SLA Passed |
| **Top5 Accuracy** | **1.0000** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `input_norm.weight` | `weight` | `[316]` | `float32` | `316` | 1.0200 | 0.1877 | 0.6337 | 1.7764 | 18.4345 | 0.0% |
| `input_norm.bias` | `bias` | `[316]` | `float32` | `316` | -0.0028 | 0.0504 | -0.1561 | 0.1653 | 0.8961 | 0.0% |
| `lstm.weight_ih_l0` | `weight` | `[512, 316]` | `float32` | `161,792` | -0.0005 | 0.0800 | -0.4114 | 0.3754 | 32.1780 | 0.0% |
| `lstm.weight_hh_l0` | `weight` | `[512, 128]` | `float32` | `65,536` | -0.0005 | 0.0922 | -0.3763 | 0.5061 | 23.6147 | 0.0% |
| `lstm.bias_ih_l0` | `bias` | `[512]` | `float32` | `512` | 0.0326 | 0.0709 | -0.1249 | 0.2376 | 1.7632 | 0.0% |
| `lstm.bias_hh_l0` | `bias` | `[512]` | `float32` | `512` | 0.0333 | 0.0733 | -0.1408 | 0.2718 | 1.8198 | 0.0% |
| `lstm.weight_ih_l0_reverse` | `weight` | `[512, 316]` | `float32` | `161,792` | 0.0007 | 0.0801 | -0.3739 | 0.4034 | 32.2078 | 0.0% |
| `lstm.weight_hh_l0_reverse` | `weight` | `[512, 128]` | `float32` | `65,536` | 0.0008 | 0.0914 | -0.3969 | 0.4145 | 23.4071 | 0.0% |
| `lstm.bias_ih_l0_reverse` | `bias` | `[512]` | `float32` | `512` | 0.0240 | 0.0732 | -0.1756 | 0.2308 | 1.7417 | 0.0% |
| `lstm.bias_hh_l0_reverse` | `bias` | `[512]` | `float32` | `512` | 0.0265 | 0.0719 | -0.1476 | 0.2273 | 1.7328 | 0.0% |
| `lstm.weight_ih_l1` | `weight` | `[512, 256]` | `float32` | `131,072` | -0.0006 | 0.0868 | -0.3944 | 0.3864 | 31.4338 | 0.0% |
| `lstm.weight_hh_l1` | `weight` | `[512, 128]` | `float32` | `65,536` | 0.0006 | 0.0951 | -0.5023 | 0.4064 | 24.3498 | 0.0% |
| `lstm.bias_ih_l1` | `bias` | `[512]` | `float32` | `512` | -0.0561 | 0.0722 | -0.2524 | 0.1157 | 2.0683 | 0.0% |
| `lstm.bias_hh_l1` | `bias` | `[512]` | `float32` | `512` | -0.0550 | 0.0722 | -0.2324 | 0.1019 | 2.0523 | 0.0% |
| `lstm.weight_ih_l1_reverse` | `weight` | `[512, 256]` | `float32` | `131,072` | -0.0006 | 0.0860 | -0.3672 | 0.3524 | 31.1335 | 0.0% |
| `lstm.weight_hh_l1_reverse` | `weight` | `[512, 128]` | `float32` | `65,536` | 0.0016 | 0.0958 | -0.4042 | 0.4598 | 24.5268 | 0.0% |
| `lstm.bias_ih_l1_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0576 | 0.0747 | -0.2385 | 0.1161 | 2.1325 | 0.0% |
| `lstm.bias_hh_l1_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0556 | 0.0715 | -0.2874 | 0.1151 | 2.0484 | 0.0% |
| `attention.0.weight` | `weight` | `[64, 256]` | `float32` | `16,384` | -0.0001 | 0.0666 | -0.2329 | 0.2326 | 8.5284 | 0.0% |
| `attention.0.bias` | `bias` | `[64]` | `float32` | `64` | -0.0023 | 0.1627 | -0.2833 | 0.2631 | 1.2918 | 0.0% |
| `attention.2.weight` | `weight` | `[1, 64]` | `float32` | `64` | 0.0047 | 0.0916 | -0.1616 | 0.1678 | 0.7280 | 0.0% |
| `classifier.0.weight` | `weight` | `[128, 256]` | `float32` | `32,768` | -0.0001 | 0.0623 | -0.2403 | 0.2524 | 11.2708 | 0.0% |
| `classifier.0.bias` | `bias` | `[128]` | `float32` | `128` | 0.0043 | 0.0329 | -0.0702 | 0.0790 | 0.3740 | 0.0% |
| `classifier.1.weight` | `weight` | `[128]` | `float32` | `128` | 1.0004 | 0.0353 | 0.9216 | 1.1047 | 11.3255 | 0.0% |
| `classifier.1.bias` | `bias` | `[128]` | `float32` | `128` | -0.2064 | 0.0342 | -0.3152 | -0.1383 | 2.3671 | 0.0% |
| `classifier.4.weight` | `weight` | `[64, 128]` | `float32` | `8,192` | -0.0002 | 0.0769 | -0.2803 | 0.2545 | 6.9626 | 0.0% |
| `classifier.4.bias` | `bias` | `[64]` | `float32` | `64` | 0.0025 | 0.0381 | -0.0765 | 0.0932 | 0.3030 | 0.0% |
| `classifier.5.weight` | `weight` | `[64]` | `float32` | `64` | 1.2778 | 0.0417 | 1.1908 | 1.3950 | 10.2277 | 0.0% |
| `classifier.5.bias` | `bias` | `[64]` | `float32` | `64` | 0.1389 | 0.0272 | 0.0510 | 0.2124 | 1.1316 | 0.0% |
| `classifier.8.weight` | `weight` | `[53, 64]` | `float32` | `3,392` | -0.0363 | 0.1456 | -0.4107 | 0.3042 | 8.7364 | 0.0% |
| `classifier.8.bias` | `bias` | `[53]` | `float32` | `53` | -0.0324 | 0.1621 | -0.6766 | 0.1700 | 1.1925 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T05:09:42.101069+00:00.</sub>