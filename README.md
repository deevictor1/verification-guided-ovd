# verification-guided-ovd

Reproducibility implementation of verification-gated test-time adaptation for robust open-vocabulary object detection under visual distribution shift.

## Research focus

This repository contains the implementation of verification-gated
test-time adaptation for GroundingDINO under visual distribution shift.

The experiments investigate:

1. Baseline robustness of open-vocabulary object detectors.
2. External vision-language verification using CLIP.
3. Detector-native multi-view verification.
4. Detection-level reliability assessment.
5. Verification-gated LoRA-based test-time adaptation.

## Principal detector

- Model: GroundingDINO
- Backbone: Swin-B
- Dataset: COCO val2017
- Corruption protocol: ImageNet-C-style corruptions
- Adaptation method: LoRA
- Verification: Multi-view Score-SNR and spatial consistency

## Historical experiment

The principal adaptation experiment is identified in the original
research notebooks as Block 24e.

Its original evaluation comprised:

- 200 source images
- 4 corruption types
- 3 severity levels
- 2,400 image-condition observations

The reported mean paired improvement was +0.0072 per-image
COCO AP@[0.50:0.95].

These results reproduce the original experimental analysis.
The original statistical analysis did not adjust for repeated
source images across corruption conditions.

## Repository organisation

- `src/`: Reusable implementation modules.
- `notebooks/`: Experimental execution notebooks.
- `configs/`: Experimental configuration.
- `results/`: Saved experimental outputs.
- `docs/`: Experimental protocol and implementation history.

## Reproducibility notes

This repository preserves the original experimental implementation
and its historical results.

It does not silently replace the original implementation with
subsequent corrections or alternative experimental configurations.

The calibration and evaluation procedures, adapter state handling,
model checkpoint and statistical limitations are documented
as part of the experimental protocol.

## Hardware

The principal adaptation experiment was executed using an
NVIDIA T4 GPU.

## Citation

If you use this implementation, please cite the associated
research paper:

Dada, V. D. and Shukla, S. (2026).
Verification-Gated Test-Time Adaptation for Robust
Open-Vocabulary Object Detection under Distribution Shift.
