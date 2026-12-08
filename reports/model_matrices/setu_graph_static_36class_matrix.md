# Model Evaluation Matrix: SETU-Graph v3 Spatial GCN + SO(3) Static/Numeral Disambiguator

> **Model ID:** `setu_graph_static_36class`  
> **Task:** Unrotated 3D Static Fingerspelling & Numerals (A–Z, 0–9)  
> **Architecture:** Multi-Partition Spatial GCN + Camera SO(3) Palm Basis + Twin Margin  
> **File:** `models\weights\setu_graph_static_36class.pth` (2.26 MB)  
> **Last Modified:** 2026-12-07T17:15:42.757714+00:00  
> **Total Parameters:** `587,239` (577,024 weights, 3,303 biases)  

---

## 1. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | `0.002` | Training specification |
| **Optimizer** | `AdamW` | Training specification |
| **Epochs** | `55` | Training specification |
| **Device** | `CUDA / CPU` | Training specification |

---

## 2. Evaluation & Performance Metrics

| Metric | Empirical Result | Target Benchmark |
| :--- | :--- | :--- |
| **Test Accuracy** | **0.9201** | Production SLA Passed |
| **Realsign Accuracy** | **0.9478** | Production SLA Passed |
| **Static Unrotated Accuracy** | **0.8889** | Production SLA Passed |
| **Legacy Numerals Accuracy** | **0.9617** | Production SLA Passed |
| **Latency Cpu Ms** | **4.0210** | Production SLA Passed |

---

## 3. Layer-by-Layer Weights & Biases Breakdown

| Layer / Tensor Name | Type | Shape | Dtype | Parameters | Mean | Std | Min | Max | L2 Norm | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `adj` | `parameter` | `[3, 48, 48]` | `float32` | `6,912` | 0.0206 | 0.1168 | 0.0000 | 1.0000 | 9.8564 | 96.0% |
| `node_stem.0.weight` | `weight` | `[112, 6]` | `float32` | `672` | -0.0123 | 0.2926 | -0.8784 | 0.8647 | 7.5862 | 0.0% |
| `node_stem.0.bias` | `bias` | `[112]` | `float32` | `112` | 0.0330 | 0.1818 | -0.3464 | 0.3986 | 1.9466 | 0.0% |
| `node_stem.1.weight` | `weight` | `[112]` | `float32` | `112` | 1.0452 | 0.1702 | 0.6952 | 1.4099 | 11.2059 | 0.0% |
| `node_stem.1.bias` | `bias` | `[112]` | `float32` | `112` | -0.1056 | 0.0944 | -0.4590 | 0.0870 | 1.4961 | 0.0% |
| `gcn1.proj.weight` | `weight` | `[336, 112]` | `float32` | `37,632` | -0.0011 | 0.0988 | -0.6476 | 0.5969 | 19.1679 | 0.0% |
| `gcn1.norm.weight` | `weight` | `[112]` | `float32` | `112` | 0.9561 | 0.0879 | 0.6715 | 1.1894 | 10.1609 | 0.0% |
| `gcn1.norm.bias` | `bias` | `[112]` | `float32` | `112` | -0.0063 | 0.0505 | -0.1201 | 0.1095 | 0.5358 | 0.0% |
| `gcn1.ffn.0.weight` | `weight` | `[224, 112]` | `float32` | `25,088` | 0.0040 | 0.1025 | -0.4609 | 0.5314 | 16.2404 | 0.0% |
| `gcn1.ffn.0.bias` | `bias` | `[224]` | `float32` | `224` | -0.1110 | 0.0609 | -0.2485 | 0.0376 | 1.8947 | 0.0% |
| `gcn1.ffn.3.weight` | `weight` | `[112, 224]` | `float32` | `25,088` | -0.0008 | 0.0866 | -0.4528 | 0.3893 | 13.7187 | 0.0% |
| `gcn1.ffn.3.bias` | `bias` | `[112]` | `float32` | `112` | -0.0022 | 0.0678 | -0.1625 | 0.1558 | 0.7145 | 0.0% |
| `gcn1.norm2.weight` | `weight` | `[112]` | `float32` | `112` | 0.9922 | 0.0746 | 0.7860 | 1.1586 | 10.5295 | 0.0% |
| `gcn1.norm2.bias` | `bias` | `[112]` | `float32` | `112` | 0.0091 | 0.0556 | -0.1394 | 0.1802 | 0.5936 | 0.0% |
| `gcn2.proj.weight` | `weight` | `[336, 112]` | `float32` | `37,632` | -0.0010 | 0.0926 | -0.4713 | 0.4640 | 17.9726 | 0.0% |
| `gcn2.norm.weight` | `weight` | `[112]` | `float32` | `112` | 0.9323 | 0.0906 | 0.6727 | 1.2627 | 9.9130 | 0.0% |
| `gcn2.norm.bias` | `bias` | `[112]` | `float32` | `112` | 0.0295 | 0.1217 | -0.3326 | 0.4573 | 1.3202 | 0.0% |
| `gcn2.ffn.0.weight` | `weight` | `[224, 112]` | `float32` | `25,088` | -0.0064 | 0.1041 | -0.4526 | 0.4595 | 16.5254 | 0.0% |
| `gcn2.ffn.0.bias` | `bias` | `[224]` | `float32` | `224` | -0.1550 | 0.0602 | -0.3053 | -0.0187 | 2.4871 | 0.0% |
| `gcn2.ffn.3.weight` | `weight` | `[112, 224]` | `float32` | `25,088` | -0.0013 | 0.0946 | -0.7420 | 0.4264 | 14.9838 | 0.0% |
| `gcn2.ffn.3.bias` | `bias` | `[112]` | `float32` | `112` | -0.0074 | 0.0572 | -0.1684 | 0.1668 | 0.6082 | 0.0% |
| `gcn2.norm2.weight` | `weight` | `[112]` | `float32` | `112` | 0.7946 | 0.1532 | 0.1915 | 1.1006 | 8.5629 | 0.0% |
| `gcn2.norm2.bias` | `bias` | `[112]` | `float32` | `112` | -0.1791 | 0.1104 | -0.5584 | -0.0085 | 2.2237 | 0.0% |
| `torso_anchor_stem.0.weight` | `weight` | `[48, 6]` | `float32` | `288` | 0.0150 | 0.2701 | -0.7807 | 0.6284 | 4.5834 | 0.0% |
| `torso_anchor_stem.0.bias` | `bias` | `[48]` | `float32` | `48` | 0.0507 | 0.2362 | -0.3930 | 0.4416 | 1.6568 | 0.0% |
| `torso_anchor_stem.1.weight` | `weight` | `[48]` | `float32` | `48` | 1.1626 | 0.2506 | 0.7083 | 1.7544 | 8.2355 | 0.0% |
| `torso_anchor_stem.1.bias` | `bias` | `[48]` | `float32` | `48` | -0.1465 | 0.1599 | -0.5309 | 0.1113 | 1.4939 | 0.0% |
| `anat_stem.0.weight` | `weight` | `[128, 54]` | `float32` | `6,912` | 0.0077 | 0.1235 | -0.7262 | 0.9972 | 10.2868 | 0.0% |
| `anat_stem.0.bias` | `bias` | `[128]` | `float32` | `128` | 0.0072 | 0.0963 | -0.2013 | 0.2215 | 1.0887 | 0.0% |
| `anat_stem.1.weight` | `weight` | `[128]` | `float32` | `128` | 1.1528 | 0.1661 | 0.6473 | 1.4784 | 13.1759 | 0.0% |
| `anat_stem.1.bias` | `bias` | `[128]` | `float32` | `128` | -0.1749 | 0.1013 | -0.4438 | 0.0353 | 2.2847 | 0.0% |
| `orient_stem.0.weight` | `weight` | `[96, 18]` | `float32` | `1,728` | -0.0004 | 0.1762 | -0.7388 | 0.6038 | 7.3228 | 0.0% |
| `orient_stem.0.bias` | `bias` | `[96]` | `float32` | `96` | 0.0164 | 0.1284 | -0.2112 | 0.3062 | 1.2620 | 0.0% |
| `orient_stem.1.weight` | `weight` | `[96]` | `float32` | `96` | 1.0759 | 0.1026 | 0.8771 | 1.2813 | 10.5894 | 0.0% |
| `orient_stem.1.bias` | `bias` | `[96]` | `float32` | `96` | -0.0502 | 0.0702 | -0.2096 | 0.1544 | 0.8424 | 0.0% |
| `orient_stem.4.weight` | `weight` | `[96, 96]` | `float32` | `9,216` | -0.0437 | 0.1359 | -0.9866 | 0.3859 | 13.7033 | 0.0% |
| `orient_stem.4.bias` | `bias` | `[96]` | `float32` | `96` | -0.0315 | 0.0602 | -0.1632 | 0.0952 | 0.6635 | 0.0% |
| `fusion_trunk.0.weight` | `weight` | `[320, 832]` | `float32` | `266,240` | -0.0001 | 0.0863 | -0.6813 | 0.5557 | 44.5383 | 0.0% |
| `fusion_trunk.0.bias` | `bias` | `[320]` | `float32` | `320` | 0.0058 | 0.0336 | -0.0940 | 0.1428 | 0.6097 | 0.0% |
| `fusion_trunk.1.weight` | `weight` | `[320]` | `float32` | `320` | 0.9896 | 0.2128 | 0.1922 | 2.0832 | 18.1053 | 0.0% |
| `fusion_trunk.1.bias` | `bias` | `[320]` | `float32` | `320` | -0.4763 | 0.1023 | -0.7994 | -0.2547 | 8.7142 | 0.0% |
| `fusion_trunk.4.weight` | `weight` | `[320, 320]` | `float32` | `102,400` | 0.0007 | 0.0971 | -0.5642 | 2.2696 | 31.0821 | 0.0% |
| `fusion_trunk.4.bias` | `bias` | `[320]` | `float32` | `320` | 0.0206 | 0.0696 | -0.1682 | 0.2522 | 1.2963 | 0.0% |
| `fusion_trunk.5.weight` | `weight` | `[320]` | `float32` | `320` | 1.1768 | 0.2093 | 0.1488 | 1.4160 | 21.3803 | 0.0% |
| `fusion_trunk.5.bias` | `bias` | `[320]` | `float32` | `320` | -0.3533 | 0.0956 | -0.7096 | -0.1244 | 6.5472 | 0.0% |
| `head_36.weight` | `weight` | `[36, 320]` | `float32` | `11,520` | -0.0146 | 0.1099 | -0.5143 | 0.4409 | 11.8942 | 0.0% |
| `head_36.bias` | `bias` | `[36]` | `float32` | `36` | -0.0141 | 0.0303 | -0.0681 | 0.0529 | 0.1981 | 0.0% |
| `head_domain.weight` | `weight` | `[2, 320]` | `float32` | `640` | -0.0003 | 0.0818 | -0.2569 | 0.2843 | 2.0685 | 0.0% |
| `head_domain.bias` | `bias` | `[2]` | `float32` | `2` | -0.0311 | 0.0849 | -0.0911 | 0.0289 | 0.0956 | 0.0% |
| `head_static_valid.weight` | `weight` | `[1, 320]` | `float32` | `320` | 0.1726 | 0.1572 | -0.2866 | 0.6221 | 4.1740 | 0.0% |
| `head_static_valid.bias` | `bias` | `[1]` | `float32` | `1` | 0.1778 | 0.0000 | 0.1778 | 0.1778 | 0.1778 | 0.0% |

---

<sub>Report auto-generated by SETU Model Evaluation Engine at 2026-12-07T18:55:22.946877+00:00.</sub>