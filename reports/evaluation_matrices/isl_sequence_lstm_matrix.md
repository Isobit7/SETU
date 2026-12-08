# Model Evaluation Matrix: Dynamic ISL Sequence BiLSTM + Attention

> **Model ID:** `isl_sequence_lstm`  
> **Task:** Continuous Phrase & Greeting Recognition  
> **Architecture:** 2-Layer Bidirectional LSTM + Multi-Head Attention  
> **File:** `models\weights\isl_sequence_lstm.pth` (3.69 MB)  
> **Last Modified:** 2026-11-29T06:04:43.866649+00:00  
> **Total Parameters:** `964,631` (959,560 weights, 5,071 biases)  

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
| **Test Accuracy** | **0.9167** | Production SLA Passed |
| **Fine Tuned Accuracy** | **1.0000** | Production SLA Passed |
| **Macro F1** | **0.8750** | Production SLA Passed |
| **Latency Cuda Ms** | **4.2000** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `input_norm.weight` | `weight` | `[328]` | `float32` | `328` | 1.0158 | 0.0383 | 0.9220 | 1.1250 | 18.4100 | 0.0% |
| `input_norm.bias` | `bias` | `[328]` | `float32` | `328` | -0.0021 | 0.0266 | -0.0864 | 0.0756 | 0.4825 | 0.0% |
| `lstm.weight_ih_l0` | `weight` | `[512, 328]` | `float32` | `167,936` | 0.0001 | 0.0624 | -0.2294 | 0.2289 | 25.5651 | 0.0% |
| `lstm.weight_hh_l0` | `weight` | `[512, 128]` | `float32` | `65,536` | -0.0002 | 0.0607 | -0.2143 | 0.2331 | 15.5377 | 0.0% |
| `lstm.bias_ih_l0` | `bias` | `[512]` | `float32` | `512` | -0.0109 | 0.0582 | -0.1554 | 0.1489 | 1.3386 | 0.0% |
| `lstm.bias_hh_l0` | `bias` | `[512]` | `float32` | `512` | -0.0137 | 0.0588 | -0.1513 | 0.1489 | 1.3646 | 0.0% |
| `lstm.weight_ih_l0_reverse` | `weight` | `[512, 328]` | `float32` | `167,936` | 0.0004 | 0.0623 | -0.2623 | 0.2545 | 25.5255 | 0.0% |
| `lstm.weight_hh_l0_reverse` | `weight` | `[512, 128]` | `float32` | `65,536` | -0.0004 | 0.0608 | -0.2354 | 0.2176 | 15.5692 | 0.0% |
| `lstm.bias_ih_l0_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0100 | 0.0585 | -0.1530 | 0.1452 | 1.3415 | 0.0% |
| `lstm.bias_hh_l0_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0086 | 0.0577 | -0.1491 | 0.1292 | 1.3197 | 0.0% |
| `lstm.weight_ih_l1` | `weight` | `[512, 256]` | `float32` | `131,072` | 0.0002 | 0.0583 | -0.2144 | 0.2183 | 21.1147 | 0.0% |
| `lstm.weight_hh_l1` | `weight` | `[512, 128]` | `float32` | `65,536` | 0.0002 | 0.0577 | -0.2054 | 0.1986 | 14.7744 | 0.0% |
| `lstm.bias_ih_l1` | `bias` | `[512]` | `float32` | `512` | -0.0155 | 0.0573 | -0.1513 | 0.1133 | 1.3424 | 0.0% |
| `lstm.bias_hh_l1` | `bias` | `[512]` | `float32` | `512` | -0.0167 | 0.0545 | -0.1410 | 0.1225 | 1.2883 | 0.0% |
| `lstm.weight_ih_l1_reverse` | `weight` | `[512, 256]` | `float32` | `131,072` | 0.0001 | 0.0590 | -0.2517 | 0.2335 | 21.3602 | 0.0% |
| `lstm.weight_hh_l1_reverse` | `weight` | `[512, 128]` | `float32` | `65,536` | -0.0002 | 0.0587 | -0.2238 | 0.2511 | 15.0229 | 0.0% |
| `lstm.bias_ih_l1_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0118 | 0.0580 | -0.1327 | 0.1324 | 1.3385 | 0.0% |
| `lstm.bias_hh_l1_reverse` | `bias` | `[512]` | `float32` | `512` | -0.0146 | 0.0584 | -0.1429 | 0.1431 | 1.3619 | 0.0% |
| `attention.0.weight` | `weight` | `[64, 256]` | `float32` | `16,384` | 0.0002 | 0.0452 | -0.1412 | 0.1311 | 5.7913 | 0.0% |
| `attention.0.bias` | `bias` | `[64]` | `float32` | `64` | -0.0008 | 0.0518 | -0.1392 | 0.1069 | 0.4110 | 0.0% |
| `attention.2.weight` | `weight` | `[1, 64]` | `float32` | `64` | 0.0019 | 0.0671 | -0.1310 | 0.1145 | 0.5329 | 0.0% |
| `fc.0.weight` | `weight` | `[256, 256]` | `float32` | `65,536` | -0.0002 | 0.0431 | -0.1908 | 0.1976 | 11.0231 | 0.0% |
| `fc.0.bias` | `bias` | `[256]` | `float32` | `256` | 0.0006 | 0.0411 | -0.1012 | 0.1186 | 0.6566 | 0.0% |
| `fc.1.weight` | `weight` | `[256]` | `float32` | `256` | 0.9983 | 0.0291 | 0.8494 | 1.0695 | 15.9799 | 0.0% |
| `fc.1.bias` | `bias` | `[256]` | `float32` | `256` | -0.0034 | 0.0248 | -0.1059 | 0.0533 | 0.3992 | 0.0% |
| `fc.4.weight` | `weight` | `[64, 256]` | `float32` | `16,384` | 0.0006 | 0.0456 | -0.2836 | 0.1956 | 5.8410 | 0.0% |
| `fc.4.bias` | `bias` | `[64]` | `float32` | `64` | 0.0361 | 0.0407 | -0.0685 | 0.1009 | 0.4335 | 0.0% |
| `fc.6.weight` | `weight` | `[7, 64]` | `float32` | `448` | -0.0013 | 0.0806 | -0.1908 | 0.1640 | 1.7042 | 0.0% |
| `fc.6.bias` | `bias` | `[7]` | `float32` | `7` | -0.0160 | 0.0441 | -0.0634 | 0.0684 | 0.1161 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.916873+00:00.</sub>