# Model Evaluation Matrix: Dynamic ISL Sequence BiLSTM + Attention

> **Model ID:** `isl_sequence_lstm`  
> **Task:** Continuous Phrase & Greeting Recognition  
> **Architecture:** 2-Layer Bidirectional LSTM + Multi-Head Attention  
> **File:** `models\weights\isl_sequence_lstm.pth` (1.28 MB)  
> **Last Modified:** 2026-12-09T16:19:31.456782+00:00  
> **Total Parameters:** `332,526` (329,660 weights, 2,866 biases)  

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
| **Test Accuracy** | **0.8359** | Production SLA Passed |
| **Fine Tuned Accuracy** | **1.0000** | Production SLA Passed |
| **Macro F1** | **0.8088** | Production SLA Passed |
| **Latency Cuda Ms** | **4.2000** | Production SLA Passed |
| **Top3 Accuracy** | **0.9331** | Production SLA Passed |
| **Top5 Accuracy** | **0.9514** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `input_norm.weight` | `weight` | `[316]` | `float32` | `316` | 0.9516 | 0.2553 | 0.5225 | 2.1601 | 17.5117 | 0.0% |
| `input_norm.bias` | `bias` | `[316]` | `float32` | `316` | -0.0034 | 0.0454 | -0.1370 | 0.1625 | 0.8074 | 0.0% |
| `lstm.weight_ih_l0` | `weight` | `[256, 316]` | `float32` | `80,896` | -0.0009 | 0.1104 | -0.5941 | 0.5290 | 31.3878 | 0.0% |
| `lstm.weight_hh_l0` | `weight` | `[256, 64]` | `float32` | `16,384` | -0.0012 | 0.1559 | -0.6496 | 0.6254 | 19.9527 | 0.0% |
| `lstm.bias_ih_l0` | `bias` | `[256]` | `float32` | `256` | 0.0517 | 0.1238 | -0.2702 | 0.4367 | 2.1422 | 0.0% |
| `lstm.bias_hh_l0` | `bias` | `[256]` | `float32` | `256` | 0.0527 | 0.1228 | -0.3056 | 0.4499 | 2.1351 | 0.0% |
| `lstm.weight_ih_l0_reverse` | `weight` | `[256, 316]` | `float32` | `80,896` | 0.0009 | 0.1098 | -0.7508 | 0.5198 | 31.2319 | 0.0% |
| `lstm.weight_hh_l0_reverse` | `weight` | `[256, 64]` | `float32` | `16,384` | 0.0012 | 0.1526 | -0.5792 | 0.5460 | 19.5268 | 0.0% |
| `lstm.bias_ih_l0_reverse` | `bias` | `[256]` | `float32` | `256` | 0.0753 | 0.1274 | -0.2547 | 0.4680 | 2.3647 | 0.0% |
| `lstm.bias_hh_l0_reverse` | `bias` | `[256]` | `float32` | `256` | 0.0727 | 0.1245 | -0.2050 | 0.3940 | 2.3030 | 0.0% |
| `lstm.weight_ih_l1` | `weight` | `[256, 128]` | `float32` | `32,768` | 0.0003 | 0.1208 | -0.4731 | 0.4984 | 21.8740 | 0.0% |
| `lstm.weight_hh_l1` | `weight` | `[256, 64]` | `float32` | `16,384` | 0.0003 | 0.1742 | -0.7611 | 0.7330 | 22.2995 | 0.0% |
| `lstm.bias_ih_l1` | `bias` | `[256]` | `float32` | `256` | -0.0736 | 0.1137 | -0.3529 | 0.1920 | 2.1640 | 0.0% |
| `lstm.bias_hh_l1` | `bias` | `[256]` | `float32` | `256` | -0.0831 | 0.1094 | -0.3522 | 0.2020 | 2.1958 | 0.0% |
| `lstm.weight_ih_l1_reverse` | `weight` | `[256, 128]` | `float32` | `32,768` | 0.0002 | 0.1213 | -0.4899 | 0.5173 | 21.9518 | 0.0% |
| `lstm.weight_hh_l1_reverse` | `weight` | `[256, 64]` | `float32` | `16,384` | -0.0010 | 0.1683 | -0.7080 | 0.7192 | 21.5422 | 0.0% |
| `lstm.bias_ih_l1_reverse` | `bias` | `[256]` | `float32` | `256` | -0.0632 | 0.1049 | -0.3369 | 0.1899 | 1.9562 | 0.0% |
| `lstm.bias_hh_l1_reverse` | `bias` | `[256]` | `float32` | `256` | -0.0727 | 0.1029 | -0.3712 | 0.1727 | 2.0137 | 0.0% |
| `attention.0.weight` | `weight` | `[64, 128]` | `float32` | `8,192` | -0.0018 | 0.0927 | -0.2800 | 0.3095 | 8.3889 | 0.0% |
| `attention.0.bias` | `bias` | `[64]` | `float32` | `64` | -0.0311 | 0.2892 | -0.5233 | 0.5708 | 2.3086 | 0.0% |
| `attention.2.weight` | `weight` | `[1, 64]` | `float32` | `64` | 0.0029 | 0.0835 | -0.1871 | 0.1502 | 0.6634 | 0.0% |
| `classifier.0.weight` | `weight` | `[128, 128]` | `float32` | `16,384` | -0.0008 | 0.0944 | -0.3342 | 0.3368 | 12.0806 | 0.0% |
| `classifier.0.bias` | `bias` | `[128]` | `float32` | `128` | 0.0183 | 0.0379 | -0.0855 | 0.0996 | 0.4742 | 0.0% |
| `classifier.1.weight` | `weight` | `[128]` | `float32` | `128` | 0.9516 | 0.0520 | 0.8377 | 1.0935 | 10.7819 | 0.0% |
| `classifier.1.bias` | `bias` | `[128]` | `float32` | `128` | -0.3627 | 0.0484 | -0.4983 | -0.2062 | 4.1395 | 0.0% |
| `classifier.4.weight` | `weight` | `[64, 128]` | `float32` | `8,192` | -0.0024 | 0.1011 | -0.4418 | 0.2935 | 9.1534 | 0.0% |
| `classifier.4.bias` | `bias` | `[64]` | `float32` | `64` | 0.0025 | 0.0851 | -0.2041 | 0.2523 | 0.6760 | 0.0% |
| `classifier.5.weight` | `weight` | `[64]` | `float32` | `64` | 1.3283 | 0.0863 | 1.0862 | 1.5286 | 10.6486 | 0.0% |
| `classifier.5.bias` | `bias` | `[64]` | `float32` | `64` | -0.1431 | 0.0665 | -0.3134 | 0.0054 | 1.2604 | 0.0% |
| `classifier.8.weight` | `weight` | `[54, 64]` | `float32` | `3,456` | -0.0401 | 0.1681 | -0.3702 | 0.4572 | 10.1572 | 0.0% |
| `classifier.8.bias` | `bias` | `[54]` | `float32` | `54` | -0.0145 | 0.1106 | -0.3266 | 0.1780 | 0.8120 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T17:27:58.845547+00:00.</sub>