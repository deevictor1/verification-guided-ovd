# Experimental Provenance

## 1. Purpose

This document records the provenance of the experimental implementation and results presented in the associated research manuscript, *Verification-Gated Test-Time Adaptation for Robust Open-Vocabulary Object Detection*.

The repository provides a curated reproduction of experiments originally developed and executed through research notebooks. It preserves the historical experimental configurations and implementation behaviour rather than silently introducing subsequent methodological changes.

The principal adaptation experiment is identified in the original research notebooks as **Block 24e**.

## 2. Original Experimental Source

The principal implementation was derived from:

- Original notebook: `scaling-up-block-24e.ipynb`
- Original research notebook: `cratt-rq1-new.ipynb`
- Execution environment: Kaggle
- Hardware: NVIDIA T4 GPU
- Principal detector: GroundingDINO Base (Swin-B)

The consolidated Block 24e notebook describes itself as a recovery and rerun of the original implementation in a fresh Kaggle session. Its code was copied from the original research notebook, with the principal evaluation size increased from 50 to 200 images per experimental condition.

The original experiment identifier, Block 24e, is retained for traceability.

## 3. Model and Dataset Configuration

### 3.1 Object Detector

The principal detector was:

- Model identifier: `IDEA-Research/grounding-dino-base`
- Architecture: GroundingDINO
- Backbone: Swin-B

The notebook also loaded YOLO-World and CLIP for other experimental stages. However, Block 24e's principal adaptation experiment used GroundingDINO.

The model was loaded using the Hugging Face Transformers implementation.

The original notebook did not pin a specific model revision or commit hash. Consequently, the repository identifies the model by its original model identifier rather than claiming an immutable checkpoint revision.

### 3.2 Dataset

The evaluation used COCO val2017.

The principal adaptation experiment used 200 source images across four corruption types and three severity levels.

The corruption types were:

- Gaussian noise
- Motion blur
- Snow
- Contrast

The severity levels were 1, 3 and 5.

This produced:

- 200 source images
- 4 corruption types
- 3 severity levels
- 12 experimental conditions
- 2,400 image-condition observations

The same source-image pool was used across the corruption conditions.

## 4. Detector-Native Multi-View Verification

The verification mechanism generated five views of each input image:

1. Original reference image
2. Brightness-transformed image
3. Contrast-transformed image
4. Saturation-transformed image
5. Hue-transformed image

The same detector processed all five views.

Detections in transformed views were associated with reference-view detections using bounding-box intersection over union (IoU), with a matching threshold of 0.40.

Two reliability signals were calculated:

- Score-SNR, representing detector-confidence stability across matched views.
- Spatial consistency, representing the proportion of the five views in which a corresponding detection was identified.

The combined reliability score used weights of:

- Normalised Score-SNR: 0.6
- Spatial consistency: 0.4

The normalised Score-SNR was capped at 2.0.

## 5. Calibration Provenance

For the original Block 24e configuration, calibration was performed using clean images.

The recorded calibration procedure used the first ten images in the image pool and collected 143 eligible detections.

The calibration involved two percentile calculations:

1. The 25th percentile of raw Score-SNR values established the SNR normalisation baseline.
2. The 25th percentile of the resulting joint reliability scores established the verification threshold.

The recorded calibration values were:

| Parameter | Value |
|---|---:|
| Calibration images | 10 |
| Eligible calibration detections | 143 |
| SNR normalisation baseline | 34.411 |
| Joint-score threshold | 0.9649 |
| SNR percentile | 25th |
| Joint-score percentile | 25th |
| Normalised SNR cap | 2.0 |
| Normalised SNR weight | 0.6 |
| Spatial consistency weight | 0.4 |

The calibration images were subsequently included in the 200-image evaluation pool. Calibration and evaluation were therefore not fully independent.

A separate calibration artefact for this execution was not preserved. The reported calibration values are taken from the recorded execution output of the original Block 24e notebook.

## 6. Test-Time Adaptation Configuration

The principal adaptation experiment used Low-Rank Adaptation (LoRA) applied to GroundingDINO.

The recorded configuration included:

| Parameter | Value |
|---|---:|
| LoRA rank | 4 |
| LoRA alpha | 8 |
| LoRA scaling factor | 2.0 |
| Target projections | Query and value |
| Optimiser | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Maximum update steps | 5 |
| Gradient clipping norm | 1.0 |

The implementation used an episodic adaptation loop.

A new AdamW optimiser was created for each image. Before each image, the LoRA B matrices were zeroed. The LoRA A matrices were not reinitialised and therefore retained their values across images.

This describes the historical implementation faithfully. It should not be interpreted as a complete reset of all trainable adapter parameters.

## 7. Corruption Reproducibility

The implementation used deterministic corruption seeding based on the image identifier, corruption type and severity.

The notebook also fixed the global Python, NumPy and PyTorch random seeds.

The environment included compatibility patches for the installed NumPy and scikit-image versions used by the image-corruption implementation.

These measures were intended to improve execution reproducibility within the original Kaggle environment.

## 8. Principal Adaptation Results

The original Block 24e evaluation recorded 2,400 image-condition observations.

The reported overall mean paired improvement was:

| Metric | Recorded result |
|---|---:|
| Mean per-image AP improvement | +0.0072 |
| 95% confidence interval | [0.0052, 0.0091] |
| Paired t-statistic | 7.281 |
| Paired t-test p-value | < 0.0001 |
| Wilcoxon signed-rank p-value | < 0.0001 |
| Cohen's d | 0.149 |
| Observations | 2,400 |

These values reproduce the original notebook's statistical output.

The observations are not fully independent because the same 200 source images appear across multiple corruption types and severity levels. The original pooled statistical analysis did not account for this repeated source-image structure.

Accordingly, the reported confidence interval and significance tests should be interpreted in the context of the original pooled analysis, rather than as cluster-adjusted inference.

## 9. Implementation History and Fidelity

This repository separates the historical implementation from subsequent methodological development.

The objective is to preserve the experimental behaviour associated with the results reported in the original research notebooks.

In particular:

- The original calibration configuration is retained.
- The original LoRA state-reset behaviour is retained.
- The original corruption protocol is retained.
- The original evaluation sample and experimental conditions are retained.
- The original statistical outputs are identified as historical results.

Any future corrections, alternative calibration procedures, changes to adapter-state handling or additional experimental configurations must be identified separately.

Results from modified implementations must not be attributed to Block 24e unless they are supported by the corresponding original execution records.

## 10. Reproducibility Limitations

The following limitations should be considered when reproducing the original experiment:

1. The calibration images overlap with the evaluation image pool.
2. The standalone calibration artefact was not preserved.
3. The original notebook does not pin an immutable Hugging Face model revision.
4. LoRA B is reset between images, but LoRA A persists.
5. The original pooled statistical analysis does not account for repeated observations from the same source images.
6. Reproducing the original numerical results may depend on library versions, model revisions, hardware and execution environment.

These limitations are documented to preserve transparency about the original experimental implementation.

## 11. Reproduction Principle

The implementation in this repository is intended to provide traceability between the original research notebooks, the experimental procedures and the results reported in the associated manuscript.

The repository preserves the historical experiment as executed. It does not claim that every implementation choice represents an optimal or fully isolated test-time adaptation protocol.

Subsequent methodological improvements should be documented and evaluated as distinct experimental configurations.
