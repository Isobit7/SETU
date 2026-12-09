# Model Evaluation Matrix: Facial Expression Meaning-Shift ResMLP (6-Class)

> **Model ID:** `facial_expression_mlp`  
> **Task:** Facial Non-Manual Meaning Shift (Neutral, Question, Polite, Negate, Urgent, Unwell)  
> **Architecture:** Standardized 2-Block Residual MLP (84->320->128->6)  
> **File:** `models\weights\facial_expression_mlp.pth` (1.87 MB)  
> **Last Modified:** 2026-11-29T17:31:45.161864+00:00  
> **Total Parameters:** `487,028` (479,936 weights, 3,462 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.002` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Dropout** | `0.28` | Training specification |
| **Epochs** | `75` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.6190** | Production SLA Passed |
| **Macro F1** | **0.5915** | Production SLA Passed |
| **Rafdb Test Accuracy** | **0.7028** | Production SLA Passed |
| **Latency Onnx Ms** | **0.1060** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `x_mean` | `parameter` | `[84]` | `float32` | `84` | 0.1402 | 0.2141 | -0.1278 | 1.2917 | 2.3358 | 0.0% |
| `x_inv_std` | `parameter` | `[84]` | `float32` | `84` | 763.2850 | 2585.9397 | 3.1321 | 10000.0000 | 24575.7324 | 0.0% |
| `stem.0.weight` | `weight` | `[320, 84]` | `float32` | `26,880` | -0.0056 | 0.1010 | -0.5133 | 0.4661 | 16.5877 | 0.0% |
| `stem.0.bias` | `bias` | `[320]` | `float32` | `320` | 0.0067 | 0.0626 | -0.1101 | 0.1106 | 1.1243 | 0.0% |
| `stem.1.weight` | `weight` | `[320]` | `float32` | `320` | 1.1385 | 0.0682 | 0.9235 | 1.3159 | 20.4025 | 0.0% |
| `stem.1.bias` | `bias` | `[320]` | `float32` | `320` | -0.3892 | 0.0696 | -0.5691 | -0.1869 | 7.0716 | 0.0% |
| `stem.1.running_mean` | `running_mean` | `[320]` | `float32` | `320` | 0.0078 | 0.0626 | -0.1127 | 0.1187 | 1.1259 | 0.0% |
| `stem.1.running_var` | `running_var` | `[320]` | `float32` | `320` | 0.6208 | 0.2484 | 0.2589 | 2.2328 | 11.9577 | 0.0% |
| `stem.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `res1.block.0.weight` | `weight` | `[320, 320]` | `float32` | `102,400` | -0.0060 | 0.0770 | -0.3844 | 0.3050 | 24.7121 | 0.0% |
| `res1.block.0.bias` | `bias` | `[320]` | `float32` | `320` | 0.0040 | 0.0318 | -0.0553 | 0.0557 | 0.5732 | 0.0% |
| `res1.block.1.weight` | `weight` | `[320]` | `float32` | `320` | 1.1104 | 0.0725 | 0.9015 | 1.3136 | 19.9051 | 0.0% |
| `res1.block.1.bias` | `bias` | `[320]` | `float32` | `320` | -0.3456 | 0.0759 | -0.6104 | -0.1119 | 6.3283 | 0.0% |
| `res1.block.1.running_mean` | `running_mean` | `[320]` | `float32` | `320` | -0.1324 | 0.1808 | -0.5631 | 0.3464 | 4.0047 | 0.0% |
| `res1.block.1.running_var` | `running_var` | `[320]` | `float32` | `320` | 1.2553 | 0.2216 | 0.7995 | 2.2923 | 22.8021 | 0.0% |
| `res1.block.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `res1.block.4.weight` | `weight` | `[320, 320]` | `float32` | `102,400` | -0.0054 | 0.0729 | -0.3263 | 0.3264 | 23.3779 | 0.0% |
| `res1.block.4.bias` | `bias` | `[320]` | `float32` | `320` | 0.0010 | 0.0326 | -0.0561 | 0.0555 | 0.5830 | 0.0% |
| `res1.block.5.weight` | `weight` | `[320]` | `float32` | `320` | 1.0177 | 0.0871 | 0.8151 | 1.3411 | 18.2713 | 0.0% |
| `res1.block.5.bias` | `bias` | `[320]` | `float32` | `320` | -0.2197 | 0.0749 | -0.4127 | 0.0219 | 4.1511 | 0.0% |
| `res1.block.5.running_mean` | `running_mean` | `[320]` | `float32` | `320` | -0.1542 | 0.2500 | -0.8344 | 0.6794 | 5.2482 | 0.0% |
| `res1.block.5.running_var` | `running_var` | `[320]` | `float32` | `320` | 1.8049 | 0.5442 | 0.8274 | 4.0453 | 33.7185 | 0.0% |
| `res1.block.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `res2.block.0.weight` | `weight` | `[320, 320]` | `float32` | `102,400` | -0.0018 | 0.0589 | -0.3144 | 0.2507 | 18.8419 | 0.0% |
| `res2.block.0.bias` | `bias` | `[320]` | `float32` | `320` | 0.0004 | 0.0333 | -0.0556 | 0.0559 | 0.5939 | 0.0% |
| `res2.block.1.weight` | `weight` | `[320]` | `float32` | `320` | 1.0540 | 0.0655 | 0.8963 | 1.2836 | 18.8899 | 0.0% |
| `res2.block.1.bias` | `bias` | `[320]` | `float32` | `320` | -0.1112 | 0.0593 | -0.2517 | 0.0408 | 2.2525 | 0.0% |
| `res2.block.1.running_mean` | `running_mean` | `[320]` | `float32` | `320` | 0.1105 | 0.2590 | -0.7502 | 0.8072 | 5.0301 | 0.0% |
| `res2.block.1.running_var` | `running_var` | `[320]` | `float32` | `320` | 13.3468 | 5.0121 | 5.3848 | 30.3435 | 254.9848 | 0.0% |
| `res2.block.1.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `res2.block.4.weight` | `weight` | `[320, 320]` | `float32` | `102,400` | -0.0082 | 0.0658 | -0.3692 | 0.2817 | 21.2315 | 0.0% |
| `res2.block.4.bias` | `bias` | `[320]` | `float32` | `320` | 0.0001 | 0.0327 | -0.0557 | 0.0554 | 0.5836 | 0.0% |
| `res2.block.5.weight` | `weight` | `[320]` | `float32` | `320` | 0.8789 | 0.0691 | 0.6940 | 1.1406 | 15.7709 | 0.0% |
| `res2.block.5.bias` | `bias` | `[320]` | `float32` | `320` | -0.2197 | 0.0749 | -0.4127 | 0.0219 | 4.1511 | 0.0% |
| `res2.block.5.running_mean` | `running_mean` | `[320]` | `float32` | `320` | -0.4413 | 0.8823 | -2.2575 | 2.1135 | 17.6244 | 0.0% |
| `res2.block.5.running_var` | `running_var` | `[320]` | `float32` | `320` | 9.8717 | 3.6740 | 3.3251 | 22.2342 | 188.3877 | 0.0% |
| `res2.block.5.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `head.1.weight` | `weight` | `[128, 320]` | `float32` | `40,960` | -0.0072 | 0.0715 | -0.4065 | 0.2776 | 14.5496 | 0.0% |
| `head.1.bias` | `bias` | `[128]` | `float32` | `128` | 0.0039 | 0.0315 | -0.0553 | 0.0557 | 0.3575 | 0.0% |
| `head.2.weight` | `weight` | `[128]` | `float32` | `128` | 1.0272 | 0.0432 | 0.9441 | 1.1505 | 11.6321 | 0.0% |
| `head.2.bias` | `bias` | `[128]` | `float32` | `128` | -0.0700 | 0.0529 | -0.2094 | 0.0382 | 0.9910 | 0.0% |
| `head.2.running_mean` | `running_mean` | `[128]` | `float32` | `128` | -0.8034 | 0.5498 | -1.9672 | 0.3956 | 11.0003 | 0.0% |
| `head.2.running_var` | `running_var` | `[128]` | `float32` | `128` | 3.6801 | 1.3309 | 1.6386 | 8.0260 | 44.2543 | 0.0% |
| `head.2.num_batches_tracked` | `parameter` | `[]` | `int64` | `1` | 2150.0000 | 0.0000 | 2150.0000 | 2150.0000 | 2150.0000 | 0.0% |
| `head.5.weight` | `weight` | `[6, 128]` | `float32` | `768` | -0.0135 | 0.0850 | -0.2881 | 0.1330 | 2.3839 | 0.0% |
| `head.5.bias` | `bias` | `[6]` | `float32` | `6` | 0.0125 | 0.0671 | -0.0737 | 0.0882 | 0.1530 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-09T17:27:58.785786+00:00.</sub>