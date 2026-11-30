# Phase 1 — Problem Definition and Research Hypotheses

**Project title:** The Tumor Paradox: Can AI Be Right Without Looking at the Tumor?

## 1. Problem definition

Deep learning models, particularly Convolutional Neural Networks (CNNs), can achieve high accuracy in brain tumor classification using MRI images.

However, high accuracy does not necessarily guarantee that the model relies on medically relevant information. Instead of analyzing the tumor itself, a model may exploit surrounding anatomical structures, image characteristics or spurious correlations within the dataset.

Our project aims to investigate the relationship between **classification performance, tumor localization and model reliability**.

## 2. Research questions

- **RQ1:** Can a CNN correctly classify a brain tumor without relying primarily on the tumor region?
- **RQ2:** Does explicit tumor localization improve classification performance on unseen patients?
- **RQ3:** Can high classification accuracy hide unreliable decision-making?
- **RQ4:** How closely do model explanations correspond to expert-annotated tumor regions?

## 3. Research hypotheses

| Hypothesis | Description |
|---|---|
| **H1 — Shortcut Learning** | A CNN trained on complete MRI images may exploit information outside the tumor region to make predictions. |
| **H2 — Tumor Localization** | Restricting the input to the tumor region may improve generalization to unseen patients. |
| **H3 — Accuracy vs. Reliability** | High classification accuracy does not necessarily imply medically relevant decision-making. |
| **H4 — Explainability** | Model explanations may reveal discrepancies between influential image regions and actual tumor locations. |
| **H5 — Contextual Learning (optional)** | A CNN may retain classification capabilities even when the tumor region is hidden. |

These hypotheses are assumptions to be experimentally tested, not conclusions that we have already established.

## 4. Relevant concepts

| Concept | Definition |
|---|---|
| **MRI** | Magnetic Resonance Imaging, a medical imaging technique used to visualize internal tissues. |
| **CNN** | A deep learning architecture designed to extract and learn spatial features from images. |
| **Image Classification** | Assigning an image to a predefined category, such as a tumor type. |
| **Tumor Localization** | Identifying the spatial position of a tumor within an MRI image. |
| **ROI** | Region of Interest — a selected image region containing the tumor. |
| **Shortcut Learning** | When a model exploits easy but potentially unreliable correlations instead of learning the intended features. |
| **Spurious Correlation** | A statistical relationship that may not represent a meaningful underlying relationship. |
| **XAI** | Explainable Artificial Intelligence — techniques used to understand model predictions. |
| **Grad-CAM** | An explainability technique that generates heatmaps highlighting image regions influential to CNN predictions. |
| **Generalization** | The ability of a model to perform well on unseen data. |
| **Data Leakage** | When information from evaluation data unintentionally influences model training. |

## 5. Proposed experimental idea

```mermaid
flowchart TD
    D[Annotated MRI Dataset] --> A[Whole MRI]
    D --> B[Tumor ROI]
    D --> C[Tumor hidden]
    A --> M1[CNN A]
    B --> M2[CNN B]
    C --> M3[CNN C]
    M1 --> R[Performance & Explainability Analysis]
    M2 --> R
    M3 --> R
    subgraph EA[Experiment A]
        A
        M1
    end
    subgraph EB[Experiment B]
        B
        M2
    end
    subgraph EC[Optional C]
        C
        M3
    end
```

*Provisional experimental framework — schematic MRI illustrations.*

## 6. Main objective

The objective is not simply to build a highly accurate brain tumor classifier, but to investigate whether its predictions are based on relevant tumor information and whether explicit tumor localization can improve its reliability and generalization.

---

**Important scientific considerations:** Grad-CAM alone cannot prove what a model relies on. Information outside the tumor is not necessarily irrelevant, and hiding the tumor may introduce artificial patterns that influence predictions.

The third experiment remains optional, and our dataset, architectures, evaluation metrics and technical methodology are not yet finalized.

**Phase 1 — Problem comprehension completed (initial version)**

**Next phase:** Scientific background and understanding the fundamental concepts before moving to dataset exploration and implementation.
