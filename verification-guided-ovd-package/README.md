# verification-guided-ovd

Minimal reviewer package for:

**Dada, V. D. and Shukla, S. (2026). _Verification-Gated Test-Time Adaptation
for Robust Open-Vocabulary Object Detection under Distribution Shift._**

This package abstracts only the code needed to inspect and rerun the paper's
detector-native verification gate, sequential LoRA adaptation, reliability
analysis and pooled statistics. It is not a copy of the comprehensive
dissertation repository and does not contain the survey, robustness sweeps,
external-oracle configuration code, demos or exploratory diagnostics.

> **Status:** local review package. It has not been pushed to GitHub as part of
> this preparation step.

## Headline traced results

| Result | Recorded value |
|---|---:|
| Mean paired per-image AP improvement | **+0.0072** |
| Pooled paired 95% CI | **[0.0052, 0.0091]** |
| Paired t | 7.281 |
| Wilcoxon W | 53,347 |
| Cohen's d | 0.149 |
| Adaptation observations | 2,400 image-condition rows |
| Verified precision | 0.658 (736/1,119) |
| Rejected precision | 0.474 (713/1,505) |
| Reliability odds ratio | 2.14 |
| Reliability AUC-ROC / average precision | 0.626 / 0.690 |

Machine-readable copies are in `results/headline_results.json`,
`results/headline_results.csv` and `results/reliability_summary.csv`.
These are transcribed recorded outputs, not newly generated results.

## Claim-to-code map

| Paper claim | Package location | Evidence status |
|---|---|---|
| Five-view detector-native Score-SNR plus spatial consistency | `src/gate.py` | Abstracted from original Block 24 logic |
| Fixed threshold calibrated before corrupted evaluation | `src/gate.py`, `configs/paper.json` | First 10 clean pool images; 143 eligible detections; SNR baseline 34.411; tau 0.9649 |
| Sequential LoRA adaptation | `src/lora.py`, `src/adaptation.py` | Rank 4, alpha 8; B zeroed and optimiser renewed per image; A retained |
| +0.0072 mean paired AP improvement | `scripts/run_paper_protocol.py`, `src/statistics.py`, `results/` | Recorded Block 24e output; pooled analysis |
| Verified detections more likely correct | `src/reliability.py`, `results/reliability_summary.csv` | Motion blur and contrast, severity 5; N=2,624 |
| Continuous reliability discrimination | `src/reliability.py`, `results/` | AUC-ROC 0.626; average precision 0.690 |
| Twelve frozen external-verifier configurations gave no reliable generalising gain | `docs/provenance.md` | Summary only; configuration code intentionally omitted from this minimal package |
| Representational Asymmetry Problem | Manuscript interpretation | Diagnostic framing, not a theorem or a standalone code result |

No untraced replication odds ratio, qualitative verified-count pair, precise
latency figure or mixed-comparator external-verifier gain range is included.

## Exact recorded protocol

- Detector: GroundingDINO Base (Swin-B), model identifier
  `IDEA-Research/grounding-dino-base`; no immutable revision was pinned.
- Data: MS-COCO val2017.
- Prompt: the 80 COCO category names joined with `" . "` and a final `" ."`.
- Detector extraction in the abstracted Block 24 path uses the processor's
  grounded-object-detection post-processing with text threshold 0.12.
  A separate patched category-extraction path with box threshold 0.25 existed
  in the dissertation code; this package does not claim it was the Block 24e
  extraction path.
- Adaptation pool: 200 source images reused under Gaussian noise, motion blur,
  snow and contrast at severities 1, 3 and 5: 2,400 image-condition rows.
- Corruption seeding is deterministic from image ID, corruption and severity
  using the offsets in `src/corruptions.py`.
- Verification views: reference image plus four photometric variants. In the
  original Block 24 augmentation, every variant receives seeded random
  brightness and contrast adjustment, then saturation, Gaussian blur or hue
  adjustment according to view seed. This is more exact than describing the
  views as one named perturbation each.
- A perturbed-view detection matches a reference detection at IoU >= 0.40.
  The original matching does not additionally require the same label.
- Score-SNR is mean matched confidence divided by
  `standard deviation + 1e-4`. Spatial consistency is matched views / 5.
- Joint score:
  `spatial_consistency^0.4 * min(Score-SNR / SNR_baseline, 2.0)^0.6`.
- Calibration eligibility requires spatial consistency >= 2/5.
  Calibration used clean versions of the first 10 pool images and yielded
  143 eligible detections. The 25th percentile of Score-SNR gave baseline
  34.411; the 25th percentile of the resulting joint scores gave tau 0.9649.
  Tau was then fixed across corruption types and severities.
- LoRA rank 4, alpha 8, scale 2.0, injected into query/value projections in
  GroundingDINO encoder and decoder modules. Other parameters are frozen.
- Before each image, LoRA B matrices are zeroed and a fresh AdamW optimiser is
  created. **LoRA A matrices retain their values across images.** This is a
  sequential protocol, not a full episodic reset.
- If at least one detection passes the gate, up to five gradient steps minimise
  negative mean maximum sigmoid score over detector queries matched to verified
  boxes at IoU > 0.25. AdamW learning rate and weight decay are both 1e-4;
  gradient norm is clipped to 1.0. If no detection passes, no update occurs.
- Per-image AP is COCO AP@[0.50:0.95] from `pycocotools`, restricted to that
  image. The comparator is the unadapted detector on the same corrupted image.
- Reliability correctness requires the same category and IoU >= 0.50, with
  greedy one-to-one ground-truth claiming within each category in detection
  order.

## Limitations that must remain visible

1. Calibration images were the first 10 images in the same pool later used for
   evaluation. Calibration used clean versions and tau was fixed before
   corrupted evaluation, but calibration and evaluation were not disjoint.
2. LoRA A persisted across images while B and the optimiser were renewed.
3. The 2,400 rows repeat 200 source images across 12 conditions. The recorded
   CI and tests are pooled paired analyses and do not model source-image
   clustering.
4. Exact evaluation image IDs, a standalone calibration artefact, initial
   LoRA A state, pinned model revision and pinned dependency lockfile were not
   preserved.
5. The package therefore supports protocol inspection and approximate rerun,
   not a promise of bit-identical reproduction.
6. Results cover one detector family and synthetic COCO corruption; they do
   not establish universal or real-time adaptation benefit.

## Running

Install dependencies in a GPU environment, download COCO val2017 images and
`instances_val2017.json`, then run:

```bash
python scripts/run_paper_protocol.py \
  --annotations /path/to/instances_val2017.json \
  --image-dir /path/to/val2017 \
  --output-dir outputs/paper_protocol
```

The runner selects the first 200 annotated images in sorted filename order,
calibrates on clean versions of the first 10, checkpoints one CSV row per
image-condition, and writes calibration, per-image and summary files. Because
the original image-ID list was not preserved, this selection rule is explicit
but may not recover the identical historical pool.

To use the recorded calibration constants instead of recalibrating:

```bash
python scripts/run_paper_protocol.py \
  --annotations /path/to/instances_val2017.json \
  --image-dir /path/to/val2017 \
  --output-dir outputs/paper_protocol_recorded_calibration \
  --use-recorded-calibration
```

Summarise an existing per-image CSV with:

```bash
python scripts/summarise_results.py outputs/paper_protocol/per_image_results.csv
```

## Repository contents

- `configs/paper.json` — recorded protocol constants.
- `src/` — detector wrapper, corruption seeding, gate, LoRA, adaptation,
  COCO AP, reliability and pooled statistics.
- `scripts/` — end-to-end protocol runner and CSV summariser.
- `results/` — traced headline values only.
- `docs/provenance.md` — source mapping, omissions and reproducibility limits.
- `requirements.txt` — dependency list; versions were not pinned historically.

## Intentionally omitted

- Comprehensive dissertation notebooks and exploratory blocks.
- Survey material and literature-search artefacts.
- Fifteen-corruption robustness sweeps, YOLO-World and LVIS pilot.
- Twelve external-verifier configuration implementations.
- Training-free recalibration, entropy diagnostic, timing diagnostic and demo.
- Raw per-image/per-detection historical outputs, because they were not
  preserved as standalone files in the audited sources.
- Licence file, pending Victor's choice.

## Before any GitHub push

Victor should approve the exact contents, licence, author/citation metadata,
whether historical notebooks remain alongside this package or are replaced,
and whether to add raw outputs or image IDs if he can locate them.
