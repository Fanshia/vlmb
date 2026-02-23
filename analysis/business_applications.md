# VLM Blind Spots in Business Applications
## Research Notes & Literature Review

---

## Framing

Business VLM tasks can be decomposed into two layers:
- **High-level reasoning** — interpreting meaning, summarizing, answering questions (VLMs are generally good here)
- **Low-level perception** — counting, localization, line-following, metric reading (VLMs are systematically weak here)

The "VLMs Are Blind" benchmark specifically stress-tests the low-level layer.
The question is: **which business tasks depend critically on low-level perception, and what breaks?**

---

## 1. Finance & Investment

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Reading earnings decks / investor reports | Chart interpretation (bar, line, waterfall) | Axis reading, trend direction, value extraction |
| Financial table extraction from PDFs | Table structure parsing | Column alignment, merged cell handling |
| Candlestick / technical chart analysis | Pattern recognition in time-series charts | Spatial ordering, overlap detection |
| Detecting misleading visualizations | Chart integrity checking | Scale distortion, truncated axes |

### Findings
- In a sample of 150 real financial document understanding cases, **GPT-4 Turbo with retrieval failed or hallucinated on 81% of questions** related to financial documents.
- VLMs add contextual information not present in source (e.g., inferring column names that are plausible but inaccurate).
- Complex tables — multi-level headers, merged cells, rotated text — cause VLMs to omit rows/columns or hallucinate structure.
- Lightweight VLMs "fail to produce parsable markup sequences when tasked with complex scenarios such as large, intricate tables."
- Specialized extraction pipelines (Azure Document Intelligence, Amazon Textract) still outperform general-purpose VLMs for structured financial tables.
- Best VLM accuracy on visualization literacy tests (CALVI benchmark): **max 30%** on identifying misleading charts.
- Chart reading accuracy varies widely: line charts 76–96%, bubble/complex charts 18–61%.

### Sources
- [LLMs for Financial Document Analysis: SEC Filings & Decks — IntuitionLabs](https://intuitionlabs.ai/pdfs/llms-for-financial-document-analysis-sec-filings-decks.pdf)
- [Benchmarking VLMs on Standardized Visualization Literacy Tests — EuroVis 2025](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70137?af=R)
- [Claude Vision for Document Analysis — GetStream](https://getstream.io/blog/anthropic-claude-visual-reasoning/)

---

## 2. Healthcare & Medical Imaging

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Radiology report generation | Abnormality detection in X-ray/CT | Spatial localization of findings |
| Pathology slide reading | Cellular pattern recognition | Fine-grained texture discrimination |
| Anatomy grounding | Linking text descriptions to image regions | Precise spatial grounding |
| Medical coding (ICD/CPT) | Reading structured clinical documents | Dense text + table parsing |
| Visual grounding of lesions | Drawing bounding boxes around findings | Pixel-level localization |

### Findings
- 2024 systematic review covering **106 studies** (meta-analysis on 94): pooled AUC **0.86** for classification, pooled visual QA accuracy **76%**, pooled BLEU score for report generation **0.31**.
- Claude and GPT models reliably identify modality and anatomic region but **fail to detect, classify, or rule out specific abnormalities**.
- GPT-4V "exhibited limitations in detecting some fractures, discerning change in size of lesions, and consistently characterizing radiologic findings."
- Purpose-built Medical VLM-24B achieves 67.2% on MultiMedEval — a **13-point improvement** over general models, showing the gap between generalist and specialist.
- Newer grounding systems (VividMed) draw bounding boxes around lesions referenced in reports — this spatial grounding is where general VLMs fail most.

### Sources
- [Visual-language foundation models in medical imaging: systematic review and meta-analysis — ScienceDirect 2025](https://www.sciencedirect.com/science/article/abs/pii/S0169260725002871) ← **106 studies source**
- [Vision-language foundation models for medical imaging: a review — PMC 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12411343/)
- [Comparative Performance of Claude and GPT in Radiological Imaging Tasks — medRxiv 2024](https://www.medrxiv.org/content/10.1101/2024.11.16.24317414v1)
- [GPT-4 Vision: Multi-Modal Evolution and Potential Role in Radiology — PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441350/)
- [Toward Foundation Models in Radiology? Quantitative Assessment of GPT-4V — PubMed](https://pubmed.ncbi.nlm.nih.gov/39589253/)

---

## 3. Manufacturing & Quality Control

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Surface defect detection | Anomaly detection on product surfaces | Sub-pixel texture discrimination |
| Assembly verification | Component placement checking | Spatial relationship reasoning |
| Blueprint / CAD comprehension | Engineering drawing interpretation | Line following, symbol recognition |
| Gauge / instrument reading | Extracting numeric values from analog displays | Pointer localization, tick-mark counting |
| Open-set defect detection | Identifying novel/unseen defect classes | Generalizable anomaly perception |

### Findings
- NVIDIA Cosmos Reason VLM achieves >**96% accuracy** on wafer map defect classification with few-shot learning — but this is a specialized model.
- Current 60–80% success rates in unstructured manufacturing environments "limit deployment to supervised automation."
- VLMs struggle with **fine-grained perception** — "low-level visual cues, precise geometry, and subtle changes" — even when high-level reasoning is strong.
- **MeasureBench (2025):** Best VLM (Gemini 2.5 Pro) achieves only **30.3%** on real-world instrument reading. Models read units correctly (>90%) but fail on the actual numeric value. Pointer localization is the root failure.
- BlueprintSymVL benchmark: blueprint symbol recognition remains a weak area for general-purpose VLMs.
- Evaluation covers 1,000+ engineering drawing queries across conceptual design, detailed design, manufacturing, and education problems.

### Sources
- [MeasureBench: Benchmarking Visual Measurement Reading — arXiv 2025](https://arxiv.org/html/2510.26865v1)
- [Optimizing Semiconductor Defect Classification with Generative AI — NVIDIA Blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models)
- [Visual AI in Manufacturing: 2025 Landscape — Voxel51](https://voxel51.com/blog/visual-ai-in-manufacturing-2025-landscape)
- [Industrial Inspection: AI Powering Zero-Defect Manufacturing — Roboflow](https://blog.roboflow.com/industrial-inspection/)
- [BlueprintSymVL: benchmark for VLM symbol recognition in engineering blueprints — ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2590123025042173)
- [From concept to manufacturing: evaluating VLMs for engineering design — Springer 2025](https://link.springer.com/article/10.1007/s10462-025-11290-y)

---

## 4. Logistics & Supply Chain

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Shipping label / waybill parsing | Structured document extraction | OCR on degraded/handwritten text |
| Bill of lading processing | Complex multi-party freight document parsing | Tables + mixed handwriting |
| Pallet / inventory counting | Object counting in warehouse images | Dense counting, occlusion handling |
| Barcode context understanding | Document + code co-understanding | Spatial layout parsing |
| Proof-of-delivery processing | Handwriting + signature recognition | Fine-grained handwriting OCR |

### Findings
- VLMs cut bill-of-lading processing time "from 30 minutes to seconds" — but primary gain is speed, not accuracy.
- VLMs reduce OCR errors vs. template-based systems but introduce **semantic hallucination** — inserting plausible but incorrect field values.
- VLMs achieving "up to 60% error reduction" versus traditional OCR still implies non-trivial residual error rate in high-volume operations.
- Non-standard layouts, low-quality scans, and multilingual documents remain hard cases.

### Sources
- [Next-Gen Scanned Document Processing: VLM vs. Traditional OCR — PackageX](https://packagex.io/blog/vision-language-model)

---

## 5. Retail

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Planogram compliance | Matching shelf layout to schematic | Dense object counting, spatial ordering |
| Stockout / gap detection | Identifying empty shelf positions | Absence detection |
| Visual product search | Matching photographed item to SKU | Fine-grained product identity discrimination |
| Damage assessment on receiving | Defect detection on packaging | Surface anomaly detection |

### Findings
- 7-Eleven Taiwan deployment across **7,000+ stores**: **94.6% precision** for product detection, **99.2%** for shelf detection — but this uses specialized CV models, not general VLMs.
- Global computer vision AI in retail market: **$1.66B in 2024**, growing at 25.4% CAGR.
- General-purpose VLMs underperform specialized CV models on planogram tasks.
- Counting accuracy degrades with similar-looking adjacent products.

### Sources
- [Real-time retail planogram compliance — Nature/Scientific Reports 2025](https://www.nature.com/articles/s41598-025-27773-5)
- [Computer Vision Applications in Retail Inventory Management ROI — AI Business Research](https://useaiforbusiness.com/research/computer_vision_applications_retail_inventory_management_roi.html)

---

## 6. Insurance

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Vehicle damage assessment | Damage type + severity classification | Dent vs. scratch vs. structural damage discrimination |
| Property damage inspection | Structural damage from drone/phone photos | Spatial localization of damage regions |
| Fraud detection | Before/after image comparison | Cross-image consistency reasoning |

### Findings
- ~75% of computer vision studies in insurance focus on claims processing.
- "Estimatics Pre-Population feature cuts estimate-writing time by 50%" — but 30% of cases still require human involvement.
- **Multi-image reasoning (before/after) is a documented failure mode**: accuracy "approaches zero even with minimal distractor images" due to attention collapse across images in deeper transformer layers.
- Models trained on standard vehicle imagery fail on unusual vehicles, custom parts, or non-standard damage patterns.

### Sources
- [More Images, More Problems? Controlled Analysis of VLM Failure Modes — arXiv 2025](https://arxiv.org/html/2601.07812)
- [Computer Vision in Insurance: Benefits, Examples & Use Cases — Intelliarts](https://intelliarts.com/blog/computer-vision-in-insurance-vehicle-damage-assessment/)

---

## 7. Legal & Compliance

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Contract clause extraction | Document layout parsing | Reading order across multi-column pages |
| Table/exhibit reading | Structured legal schedule parsing | Complex table structure understanding |
| Form + annotation understanding | Mixed format docs (stamps, signatures, handwriting) | Multi-element layout comprehension |

### Findings
- General VLMs struggle with precise clause identification; specialized models (SpotDraft, Spellbook) show a clear gap vs. general-purpose performance.
- NVIDIA Nemotron Parse 1.1 addresses spatial grounding and reading-order preservation but is not yet widely deployed.
- Footnotes, marginalia, cross-references, and hierarchical clause numbering confuse layout parsing.

### Sources
- [Turn Complex Documents into Usable Data with Nemotron Parse 1.1 — NVIDIA Blog](https://developer.nvidia.com/blog/turn-complex-documents-into-usable-data-with-vlm-nvidia-nemo-retriever-parse/)

---

## 8. Engineering & Diagrams

### Business Tasks
| Business Task | Visual Reasoning Required | Underlying Perception |
|---|---|---|
| Flowchart comprehension | Process flow tracing | Line following, node-edge parsing |
| Circuit / P&ID diagram reading | Schematic element identification | Symbol recognition, connection tracing |
| Architecture diagram interpretation | Spatial relationship extraction | Hierarchical layout understanding |
| Network / infrastructure diagrams | Topology understanding | Graph structure perception |

### Findings
- Line following in schematics and blueprint symbol recognition (BlueprintSymVL benchmark) are weak for general-purpose VLMs trained on natural images.
- VLMs evaluated across 4 engineering design stages: conceptual, detailed, manufacturing, and education — performance varies significantly by stage.
- ICCV 2025 paper on autonomous driving (CAPTURE benchmark): VLMs fail specifically at "perceiving clearance of a path with respect to surrounding obstacles" — the same line-spatial reasoning required for diagrams.

### Sources
- [CAPTURE: Evaluating Spatial Reasoning in VLMs — ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Pothiraj_CAPTURE_Evaluating_Spatial_Reasoning_in_Vision_Language_Models_via_Occluded_ICCV_2025_paper.pdf)
- [CadVLM: Bridging Language and Vision in Parametric CAD — Autodesk Research](https://www.research.autodesk.com/publications/cad-vlm/)

---

## Cross-Domain: Hallucination as a Systemic Problem

A 2025 survey of VLM hallucination (DASH, ICCV 2025) identifies systematic hallucination categories:

| Hallucination Type | Description | Affected Domains |
|---|---|---|
| **Object hallucination** | Claiming objects exist that don't | Retail, logistics, manufacturing |
| **Attribute hallucination** | Wrong color, shape, posture, direction | All domains |
| **Relation hallucination** | Wrong spatial relationships | Engineering, insurance, healthcare |
| **Counting hallucination** | Wrong object count | Retail, manufacturing, logistics |
| **Cross-image hallucination** | Confusing information across images | Insurance (before/after), medical multi-view |

**Counting errors specifically:** One study found LLaVA 1.6-7B had counting mistakes in **53%** of cases vs. 26% in its prior version — regression across model versions.

### Sources
- [DASH: Detection and Assessment of Systematic Hallucinations of VLMs — ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Augustin_DASH_Detection_and_Assessment_of_Systematic_Hallucinations_of_VLMs_ICCV_2025_paper.pdf)
- [Hallucination of Multimodal Large Language Models: A Survey — arXiv 2024](https://arxiv.org/abs/2404.18930)

---

## Low-Level Perception Primitives (Root Causes)

| Primitive | Business Impact | Evidence |
|---|---|---|
| **Counting** | Inventory, defects, shapes | 53% counting error rate (LLaVA 1.6-7B) |
| **Spatial localization / grounding** | Damage location, anatomy, defect coords | Fundamental gap between language and pixel-level grounding |
| **Line following** | Flowcharts, circuits, subway maps | Weak on BlueprintSymVL; no natural-image training signal |
| **Metric / scale reading** | Gauges, chart axes, rulers | 30.3% accuracy on MeasureBench (best model) |
| **Fine-grained shape discrimination** | Touching vs. overlapping, defect type | VLMs-Are-Blind touching circles task |
| **Object relationship detection** | Assembly, layout verification | Inferred from semantics, not pixels |
| **Cross-image comparison** | Before/after, multi-view inspection | Accuracy → 0 with distractor images |
| **Dense text in images** | Tables, labels, small annotations | Degrades with low resolution / non-standard layout |
| **Color discrimination** | Defects, chart series, route colors | Documented attribute hallucination category |
| **Nested / concentric structures** | Nested org charts, Venn diagrams | VLMs-Are-Blind nested squares task |

---

## Mapping: VLMs-Are-Blind Tasks → Real Business Failures

| VLMs-Are-Blind Task | Primary Business Analogy | Root Perception Failure |
|---|---|---|
| Line intersections | Flowchart / circuit tracing | Line following + spatial intersection detection |
| Touching circles | Engineering tolerances, collision detection | Boundary state discrimination |
| Circled letter | Document annotation, form field identification | Spatial grounding of markup |
| Overlapping shapes | Chart series overlap, Olympic-ring style diagrams | Counting under occlusion |
| Nested squares | Nested org charts, concentric zone diagrams | Depth-aware counting |
| Grid rows/columns | Table structure parsing (finance, legal, logistics) | Structural grid perception |
| Subway maps | Network diagrams, flowcharts, org charts | Path tracing, route counting |

---

## Key Takeaways

1. **VLMs excel at interpretation, not perception.** Most reliable for cross-document reasoning, structured extraction from clean documents, and natural language explanation — not pixel-level detection.

2. **Specialist models significantly outperform generalists.** Medical VLM-24B: +13 points over Mistral on medical benchmarks. Retail CV systems: 94–99% accuracy using purpose-built models vs. ~60–80% for general VLMs.

3. **The OCR gap is closing but not closed.** Clean, standard-layout printed text: VLMs near OCR accuracy. Handwriting, low-contrast, non-standard layouts: specialized OCR still wins.

4. **Hallucination is the primary enterprise deployment risk.** 81% failure rate on financial document QA. Models cannot yet be trusted autonomously in high-stakes domains.

5. **Fine-grained spatial tasks are unsolved.** Instrument reading (30%), diagram line following, blueprint symbol recognition — not addressed by current general-purpose VLMs.

---

## Open Questions for This Analysis

- [ ] Does chain-of-thought prompting recover accuracy on VLMs-Are-Blind tasks?
- [ ] Is Haiku 4.5 failure consistent across image resolutions?
- [ ] Are failures asymmetric? (e.g., does model always say "Yes" for touching circles?)
- [ ] Do real business images (actual flowcharts, financial tables) show the same failure patterns as synthetic benchmark images?
- [ ] Which VLMs-Are-Blind task correlates most strongly with real-world business task failure?
