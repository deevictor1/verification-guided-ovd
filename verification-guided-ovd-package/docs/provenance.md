# Provenance note

## Purpose

This package is a minimal abstraction for reviewers of _Verification-Gated
Test-Time Adaptation for Robust Open-Vocabulary Object Detection under
Distribution Shift_. It preserves the historical protocol that produced the
reported results, including limitations, rather than silently substituting a
cleaner protocol.

## Sources used

- Evidence audit for the empirical MRes paper, 30 December 2026.
- Existing `verification-guided-ovd` README and experimental provenance text.
- Relevant comprehensive-dissertation code read as text: global constants,
  patched extraction, LoRA injection, internal gate, fixed calibration,
  statistical validation, reliability and continuous-reliability blocks.

No code from the cloned `verification-guided-ovd` repository was executed or
imported while preparing this package. New package Python was syntax-checked
only; no model, GPU or dataset run was performed.

## Historical experiment

The principal adaptation experiment is Block 24e: 200 COCO val2017 source
images, four corruptions and severities 1, 3 and 5, giving 2,400
image-condition observations on an NVIDIA T4 in Kaggle. The recorded mean
paired AP improvement was +0.0072 with pooled 95% CI [0.0052, 0.0091].

Calibration used clean versions of the first 10 pool images, 143 eligible
detections, SNR baseline 34.411 and tau 0.9649. Those images remained in the
evaluation pool.

LoRA B was zeroed and AdamW renewed before each image. LoRA A retained values
across images. The protocol is therefore sequential, not fully episodic.

Reliability analysis used motion blur and contrast at severity 5, 200 source
images per corruption and 2,624 detections. Verified precision was 0.658,
rejected precision 0.474, odds ratio 2.14, AUC-ROC 0.626 and average
precision 0.690.

## External-verifier work

The manuscript's diagnostic claim is that twelve frozen external-verifier
configurations produced no reliable, generalising positive adaptation effect,
motivating the Representational Asymmetry Problem framing. Their
implementations are intentionally omitted from this minimal package. No single
gain range is reported here because the audited values did not share a clearly
common comparator, sample size and uncertainty statement.

## Excluded untraced material

The following are deliberately absent:

- untraced independent-replication and qualitative-count claims;
- untraced precise latency claims;
- later small smoke-run results;
- any claim of formal statistical power, held-out calibration, full episodic
  reset, universal safety or real-time performance.

## Known reproducibility gaps

- Exact historical image IDs were not preserved.
- No standalone calibration artefact was preserved.
- GroundingDINO revision and dependency versions were not pinned.
- Raw historical per-image and per-detection outputs were not preserved as
  standalone files in the audited sources.
- Pooled statistics do not model repeated source images.
- The runner's sorted-first-200 selection is transparent, but may differ from
  the historical pool ordering.

## Approval needed before publication

Victor must approve package contents and licence, decide whether it replaces
or sits beside the existing notebooks, confirm citation/author metadata, and
decide whether any located raw outputs or image IDs should be added. Nothing
in this local package authorises a GitHub push.
