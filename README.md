# Precision Agriculture: Plant Disease Diagnostic Tool

**AAI 521 Computer Vision – Team 4** · University of San Diego, M.S. Applied Artificial Intelligence
Harsh Modi · Jaiganesh Nagabooshanam · Likhitha Potluri

A lightweight computer-vision model that identifies tomato leaf diseases from a single photo and is small enough to run on a phone. Models trained on the PlantVillage lab dataset are known to score ~99% on lab photos but fail on real field photos. This project measures that lab-to-field gap on the PlantDoc field dataset and tests whether **procedural background replacement** helps a model learn disease symptoms instead of the lab background.

---

## Key results

All numbers are from the final run, saved in [`results/`](results/).

| Model | Lab test accuracy | Lab test macro F1 | Field (PlantDoc) accuracy | Field macro F1 |
| --- | --- | --- | --- | --- |
| Handcrafted baseline: RBF-SVM (HSV + LBP + GLCM + HOG) | 0.9282 | 0.9161 | 0.1528 | 0.0646 |
| MobileNetV2 + background replacement (3 seeds, mean ± SD) | 0.9676 ± 0.0030 | 0.9602 ± 0.0015 | 0.2954 ± 0.0020 | 0.1591 ± 0.0068 |
| MobileNetV2, no background replacement (ablation) | 0.9783 | 0.9737 | 0.2627 | 0.1455 |
| ResNet18 + background replacement | **0.9867** | **0.9837** | **0.3003** | **0.1767** |

<details>
<summary>Per-seed MobileNetV2 results</summary>

| Seed | Lab acc | Lab macro F1 | Field acc | Field macro F1 | Epochs | Train time (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.9643 | 0.9587 | 0.2949 | 0.1524 | 14 (early stop) | 43.7 |
| 7 | 0.9702 | 0.9616 | 0.2976 | 0.1660 | 15 | 45.1 |
| 123 | 0.9683 | 0.9602 | 0.2936 | 0.1587 | 15 | 44.1 |

</details>

### Findings

1. **The lab-to-field gap is real and large.** Every model loses roughly 80–93% of its macro F1 on field photos, which reproduces the gap reported by Mohanty et al. (2016).
2. **Background replacement moved attention onto the leaf, but only slightly improved field accuracy.** The Leaf-Attention Ratio (share of Grad-CAM mass on the leaf) rose from 0.587 to 0.663, against 0.390 for uniform attention. Field macro F1 rose from 0.146 to 0.159 (+9.3% relative; single ablation seed). Removing the background shortcut helps, but scale, multiple leaves, clutter and lighting still dominate the field errors.
3. **The no-background model scores higher on lab photos** (0.974 vs 0.960 F1), consistent with it using lab-background cues that the test set shares.
4. **ResNet18 generalises best** but is about 4× larger than MobileNetV2.
5. **INT8 quantization trades accuracy for size and speed** (see below).

### Edge deployment (single-threaded x86 CPU, batch size 1)

| Model | Size on disk | CPU latency | Lab test macro F1 |
| --- | --- | --- | --- |
| RBF-SVM baseline (incl. feature extraction) | 17.91 MB | 25.22 ms | 0.9161 |
| MobileNetV2 FP32 (TorchScript) | 10.31 MB | 32.55 ms | 0.9587 |
| MobileNetV2 INT8 (PyTorch FX post-training quantization) | **3.13 MB** | **21.51 ms** | 0.8859 |
| MobileNetV2 FP32 (ONNX export) | 9.7 MB | – | 0.9587 |

INT8 is 3.3× smaller and 1.5× faster than FP32, at a cost of 7.3 macro F1 points. Latency was measured on Colab's x86 CPU, not on a phone.

---

## Repository layout

```
├── Team4_Plant_Disease_Diagnostic_Tool.ipynb   # full pipeline with outputs (Colab)
├── README.md
├── requirements.txt
├── .gitignore
├── figures/      # 13 report figures (fig1a … fig12)
└── results/      # metrics (CSV/JSON), split assignment, predictions (.npz)
```

Trained models (FP32, INT8, ONNX), full checkpoints and caches (~400 MB) are too large for GitHub: **[Google Drive folder](https://drive.google.com/drive/folders/1XtdCwi1OZ9cNO6JbmO3Atn4uZUziBVHa?usp=sharing)**

### Key result files

| File | Contents |
| --- | --- |
| `results/results_table.csv` | Lab and field metrics for every model |
| `results/mnv2_seed_summary.csv` | Mean ± SD over the three MobileNetV2 seeds |
| `results/baseline_cv.csv` | 5-fold grouped CV for SVM and Random Forest |
| `results/classification_report_mnv2_bg_s42.csv` | Per-class precision / recall / F1 |
| `results/leaf_attention.json` | Leaf-Attention Ratio for both MobileNetV2 variants |
| `results/edge_benchmark.csv` | Size, CPU latency and F1 for the baseline, FP32 and INT8 models |
| `results/confidently_wrong_review.csv` | 12 most confident test errors, for label review |
| `results/split_assignment.csv` | Train/val/test assignment and near-duplicate group of every image |
| `results/summary.json` | All headline numbers in one file |

---

## Data

| Dataset | Images used | Role | Source |
| --- | --- | --- | --- |
| PlantVillage (color + segmented), 10 tomato classes | 18,160 | Train / validation / test | [Kaggle: abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) |
| PlantDoc, 9 overlapping tomato classes | 746 | External field test set only | [GitHub: pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) |

Both datasets download automatically when the notebook runs; no data is stored in this repo.

| Class | Train | Val | Test | PlantDoc |
| --- | --- | --- | --- | --- |
| Bacterial spot | 1,483 | 327 | 317 | 110 |
| Early blight | 699 | 151 | 150 | 88 |
| Late blight | 1,339 | 282 | 288 | 111 |
| Leaf Mold | 664 | 144 | 144 | 91 |
| Septoria leaf spot | 1,245 | 264 | 262 | 151 |
| Spider mites | 1,168 | 250 | 258 | 2 |
| Target Spot | 980 | 212 | 212 | 0 (no PlantDoc class) |
| Yellow Leaf Curl Virus | 3,750 | 813 | 794 | 76 |
| Mosaic virus | 264 | 54 | 55 | 54 |
| Healthy | 1,118 | 237 | 236 | 63 |
| **Total** | **12,710** | **2,734** | **2,716** | **746** |

---

## How to run

1. Open `Team4_Plant_Disease_Diagnostic_Tool.ipynb` in Google Colab.
2. **Runtime → Change runtime type → T4 GPU.**
3. Optional: set `QUICK_MODE = True` in the config cell for a 10–15 minute end-to-end smoke test.
4. **Runtime → Run all.** Allow Google Drive access; outputs go to `MyDrive/AAI521_Team4/`.
5. If Kaggle asks for credentials, add `KAGGLE_USERNAME` and `KAGGLE_KEY` under Colab → Secrets.
6. If Colab disconnects, run all cells again: training resumes from the last epoch checkpoint saved on Drive.

A full run (5 training runs) takes about 3.5 hours on a T4; each epoch is about 170 s, limited by data loading on Colab's 2 CPU cores.

**Environment of the reported run:** PyTorch 2.14.1, Python 3.13, Google Colab. Training used a T4 GPU with mixed precision. The final evaluation pass ran on a CPU runtime in FP32, and ResNet18's last six epochs (10–15) were completed on CPU after a runtime disconnect, which explains its 272.5-minute training time.

---

## Method

| Step | What it does |
| --- | --- |
| **De-duplication** | 64-bit DCT perceptual hash per image; same-class images within 6 bits Hamming distance are grouped with union-find. Found 283 near-duplicate pairs (518 images in groups; largest group 8). |
| **Split** | `StratifiedGroupKFold` with 20 folds → 70 / 15 / 15 train / val / test; class proportions preserved; no near-duplicate group crosses splits (checked by assertion). |
| **Background replacement** | For 50% of training images, the leaf is cut out using the segmented PlantVillage mask and pasted onto one of 80 procedurally generated soil / foliage textures (5-octave fractal noise, random shadows). |
| **Augmentation** | Random resized crop (224 px, scale 0.6–1.0), horizontal and vertical flips, rotation ±25°, colour jitter, random erasing (p = 0.25). |
| **Baseline** | 410 handcrafted features (HSV histograms 48, uniform LBP 28, GLCM 10, HOG 324) → RBF-SVM vs Random Forest, chosen by 5-fold grouped CV (SVM 0.9218 ± 0.0044 vs RF 0.9138 ± 0.0113 macro F1) on a pool of 7,518 images (≤ 800 per class). |
| **Deep models** | ImageNet-pretrained MobileNetV2 and ResNet18. Phase A (epochs 1–3): frozen backbone, new head, AdamW lr 1e-3. Phase B (epochs 4–15): unfreeze top blocks (MobileNetV2 14–18; ResNet18 layer3–4), lr 1e-4. Class-weighted cross-entropy, cosine LR schedule, early stopping on validation macro F1 (patience 3), checkpoint to Drive every epoch. |
| **Evaluation** | Macro precision / recall / F1, confusion matrices, 3-seed mean ± SD, no-background ablation, lab vs field gap on PlantDoc (scored on the 9 shared classes). |
| **Interpretability** | Grad-CAM on MobileNetV2's last convolutional block; Leaf-Attention Ratio on 150 masked test images; review of the 12 most confident errors. |
| **Edge** | INT8 post-training static quantization (PyTorch FX, 512 calibration images), TorchScript size, ONNX export, single-thread CPU latency. |

---

## Figures

| File | Shows |
| --- | --- |
| `fig1a_class_distribution.png` | PlantVillage class counts with PlantDoc counts |
| `fig1b_lab_vs_field_samples.png` | Lab vs field example for each class |
| `fig2_near_duplicates.png` | Near-duplicate pairs found by perceptual hashing |
| `fig3_augmentation.png` | Background replacement and augmentation steps |
| `fig4_training_curves.png` | Two-phase training curves (MobileNetV2, seed 42) |
| `fig5_confusion_test.png` | Lab test confusion matrix |
| `fig6_per_class_f1.png` | Per-class F1: baseline vs CNNs |
| `fig7_lab_vs_field.png` | Lab vs field macro F1 |
| `fig8_confusion_plantdoc.png` | PlantDoc confusion matrix |
| `fig9_gradcam_correct.png` | Grad-CAM on correct predictions |
| `fig10_gradcam_errors_field.png` | Grad-CAM on lab errors and field images |
| `fig11_confidently_wrong.png` | Most confident test errors |
| `fig12_edge_benchmark.png` | Size, latency and F1 trade-offs |

---

## Limitations

- The training data shows one centred, detached leaf; field photos show whole plants. A leaf detector or segmenter in front of the classifier is the likely next step.
- Single-label classification cannot represent plants with more than one disease.
- The background-replacement ablation used one seed, so the field improvement is suggestive rather than conclusive.
- PlantDoc has very few images for some classes (Spider mites: 2), which makes its per-class scores noisy.
- Latency was measured on an x86 CPU; on-device (ARM) testing was not done.
- Several confidently wrong Yellow Leaf Curl Virus test images come from one photo series, which may indicate label noise in the source data.

---

## Team contributions

| Member | Responsibilities |
| --- | --- |
| **Harsh Modi** (lead) | Model architecture, training pipeline and checkpointing, quantization and edge benchmarks, repository management |
| **Jaiganesh Nagabooshanam** | Data ingestion, perceptual-hash de-duplication, grouped split, augmentation and background replacement, PlantDoc test set |
| **Likhitha Potluri** | Handcrafted baseline and cross-validation, metrics and error analysis, Grad-CAM and Leaf-Attention Ratio, report and presentation figures |

---

## References

- Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.
- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419.
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*, 249–253.
- Lapuschkin, S., et al. (2019). Unmasking Clever Hans predictors and assessing what machines really learn. *Nature Communications, 10*, 1096.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
