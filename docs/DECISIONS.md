# Scientific and Technical Decision Log

## DEC-001 — Comparative research approach

Status: Accepted

Compare whole-image classification with tumor-region classification.

## DEC-002 — Patient-level separation

Status: Accepted research principle

Prevent patient overlap between training, validation and testing sets.

## DEC-003 — Cheng Brain Tumor Dataset

Status: Provisional

Provisionally retain all 3,064 MRI slices from the original Cheng dataset, subject to full-dataset contour–mask validation and patient-level investigation of the 15 smaller slices.

The saved exploration establishes the candidate cohort and identifies the remaining validation checks. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)

Updated: 2026-12-02

## DEC-004 — Explainability

Status: Proposed

Investigate model explanations using Grad-CAM and compare them with expert tumor annotations.

## DEC-005 — Tumor-hidden experiment

Status: Optional

Investigate classification using information remaining outside the tumor region.

## DEC-006 — Deep learning framework

Status: Pending

## DEC-007 — CNN architecture

Status: Pending

Final CNN backbone selection remains open. See [DEC-009](#dec-009--variable-spatial-input-dimensions) for the agreed direction of investigation.

## DEC-008 — Location for scientific analysis reports

Status: Accepted

Use [`docs/analytics/`](analytics/) as the central location for phase-specific scientific analysis reports and their associated figures. Link to reports from the project state and decision log so the evidence, figures, interpretations and limitations stay together.

Date: 2026-12-02

The Phase 3 report and its figures are already grouped in a phase-specific directory. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)

## DEC-009 — Variable spatial input dimensions

Status: Agreed methodological direction

Investigate CNNs that accept variable spatial input dimensions, including Adaptive Average Pooling (AAP) and Spatial Pyramid Pooling (SPP). Preserve native MRI and tumor region-of-interest (ROI) dimensions whenever feasible. Avoid requiring resizing solely for architectural compatibility.

The dataset includes more than one native image size, and tumor crops can differ in extent. Variable-input architectures address input-dimension compatibility. Resolution invariance and resistance to shortcut learning still require empirical evaluation. [Phase 3 Scientific Dataset Exploration Report, §7](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md#7-potential-biases-and-shortcut-learning-signals)

Date: 2026-12-02

## DEC-010 — Whole-MRI and tumor-ROI pooling comparison

Status: Provisional

Consider comparing whole-MRI and tumor-ROI inputs with each of AAP and SPP. The proposed comparison would evaluate pooling choices alongside the accepted whole-image versus tumor-region comparison under comparable conditions and with the same patient partitions. [DEC-001](#dec-001--comparative-research-approach) · [DEC-002](#dec-002--patient-level-separation) · [Phase 3 Scientific Dataset Exploration Report, §10](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md#10-recommendations-for-phase-4)

Date: 2026-12-02

## Open Phase 4 decisions

- Final CNN backbone.
- Final pooling implementation and SPP pyramid levels.
- Batching strategy for variable-size inputs.
- Minimum supported ROI dimensions.
- Final dataset selection.
- Mitigation of resolution-related shortcuts.

## Decision recording rules

Every new decision should include:

- Decision identifier
- Status
- Description
- Justification
- Date
- Relevant evidence

A recommendation must not be treated as an approved decision.
