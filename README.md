# verification-guided-ovd

Research notebooks and experimental provenance for the CRATTT dissertation work on verification-guided test-time adaptation for open-vocabulary object detection under visual distribution shift.

## Research focus

The experiments document:

1. Open-vocabulary detector robustness under image corruptions.
2. External vision-language verification using CLIP.
3. Detector-native multi-view verification.
4. Detection-level reliability analysis.
5. Verification-gated LoRA-based test-time adaptation.

The principal adaptation experiment uses GroundingDINO Base (Swin-B) on COCO val2017 with Gaussian noise, motion blur, snow and contrast corruptions.

## Principal adaptation experiment

The main adaptation evaluation is identified in the research notebooks as Block 24e. It evaluates 200 source images under four corruption types at severities 1, 3 and 5, producing 2,400 image-condition observations.

The completed experiment reported a mean paired improvement of +0.0072 in per-image COCO AP@[0.50:0.95], with a pooled 95% confidence interval of [0.0052, 0.0091]. These are the recorded results of the original analysis.

The same 200 source images were reused across the 12 conditions. The original pooled statistical analysis treated the condition-level observations as its analysis rows and did not adjust for repeated measurements of source images. This describes the scope of the reported confidence interval and tests.

## Repository contents

- `notebooks/`: Research notebooks with experimental code and saved execution outputs.
- `docs/experimental_provenance.md`: Experimental history, parameter details and interpretation notes.
- `configs/`: Configuration-file placeholders; the recorded experiment settings are currently in the notebooks.

There is no separate `src/` implementation or `results/` output directory in this repository. The recorded numerical outputs are preserved in the notebooks; standalone result files are not currently included.

## Running the notebooks

The notebooks were developed for Kaggle and use Kaggle data paths, GPU execution and model downloads. The principal run used an NVIDIA T4 GPU. Review the relevant notebook’s setup and data requirements before running it.

The repository does not yet provide a pinned dependency lockfile or a single-command reproduction workflow. Some packages are installed in notebook cells, and the original GroundingDINO model is identified by model name rather than a pinned revision. Environment and model revisions can affect rerun outputs.

## Provenance

The notebooks preserve the experiment sequence and recorded outputs. The accompanying provenance document describes the calibration procedure, LoRA state handling, evaluation design and analysis scope so that the reported findings can be read in the context of the implementation that produced them.

## Associated manuscript

Dada, V. D. and Shukla, S. (2026). *Verification-Gated Test-Time Adaptation for Robust Open-Vocabulary Object Detection under Distribution Shift.*
