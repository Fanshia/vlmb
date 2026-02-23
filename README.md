# VLM Blind Spots — Characterizing Claude Haiku's Visual Perception Failures

A systematic empirical investigation into where and why Claude Haiku 4.5 fails at visual perception tasks.

## Core Hypothesis

> **When critical visual information is encoded by only a small fraction of visual tokens, the model selectively ignores it — regardless of image resolution, accuracy drops monotonically as the signal-to-token ratio decreases.**

## Falsification Protocol

Every observed failure is tested against three alternative explanations before being attributed to perception:

```
[Observed failure]
      │
      ▼
① Reasoning ablation — replace image with text description
  If text ≈ image accuracy → reasoning bottleneck, not perception ✗
      │
      ▼
② Output grounding — ask for natural language description (no coordinates/format)
  If model can describe but not output structured result → output grounding, not perception ✗
      │
      ▼
③ Generation bias — pixel-identical control group
  If identical input still produces wrong output → output bias, not perception ✗
      │
      ▼
[Confirmed Perception Blind Spot]
      │
      ▼
④ Difficulty gradient — vary the critical-info token ratio, plot accuracy curve
```

## Results

| Case | Task | Verdict | Key Finding |
|------|------|---------|-------------|
| 1 | Attribute Recognition | ✅ Perception | fintabnetqa 94% → DocVQA 89% → V\*Bench 46%; model denies target exists |
| 2 | Flowchart Tracing | ✅ Perception | Image 80% vs. text edge-list 97.5% (+17.5pp); arrow parsing fails, not reasoning |
| 3 | Visual Comparison | ⚠️ Partial | Perception failure only when visual difference < 10%; multi-step math is reasoning |
| 4 | Line Intersection | ✅ Perception | Abstract synthetic: Haiku > GPT-4o; real stock charts: 4/4 cases fail |
| 5 | Spatial Localization | ❌ Falsified | Model describes position correctly — output grounding failure, not perception |
| 6 | Chart Reasoning | ❌ Falsified | Text-input accuracy ≈ image-input; arithmetic/ratio reasoning is the bottleneck |
| 7 | Trend Analysis | 🔄 In progress | Counting inflection points since a specific month; data generator in progress |

## Project Structure

```
vlmb/
├── analysis/                        # Jupyter notebooks
│   ├── EDA.ipynb                    # Exploratory data analysis
│   ├── perception_1_spatial_localization.ipynb   # Case 5: UI localization (falsified)
│   ├── perception_2_binary_state.ipynb           # Binary state detection
│   ├── perception_3_flowchart.ipynb              # Case 2: Flowchart tracing
│   ├── perception_4_table_vqa.ipynb              # Case 1: Table VQA (fintabnetqa)
│   ├── perception_5_charts.ipynb                 # Case 3 & 6: ChartQA comparison
│   ├── perception_6_diff_detection.ipynb         # Diff detection (skipped)
│   ├── perception_7_vstar.ipynb                  # Case 1: V*Bench high-res attributes
│   ├── perception_8_docvqa.ipynb                 # Case 1: DocVQA document scanning
│   ├── perception_9_mme_finance*.ipynb           # MME Finance benchmark (Haiku vs GPT)
│   ├── perception_10_vlmb_all.ipynb              # Case 4: VLMs-Are-Blind line intersections
│   ├── perception_11_trend_analysis.ipynb        # Case 7: Trend inflection counting
│   ├── perception_12_neuro_3d.ipynb              # 3D shape perception
│   └── results/                     # Saved plots and cached API responses
│
├── data/
│   ├── benchmark/                   # Public benchmark downloads
│   │   ├── download*.py             # Per-dataset download scripts
│   │   ├── chartqa/                 # ChartQA
│   │   ├── docvqa/                  # DocVQA
│   │   ├── screenspot/              # ScreenSpot
│   │   ├── vstar/                   # V*Bench
│   │   ├── vlm_b/                   # VLMs-Are-Blind
│   │   └── ...
│   └── synthetic/                   # Generated test sets
│       ├── flowchart/               # DAG flowcharts with edge annotations
│       ├── trend_analysis/          # Stock-like price curves with GT inflection points
│       ├── spatial_relations/       # UI spatial layout tests
│       └── ...
│
├── finetune_data_generate/          # Tile-based example mining (CLIP similarity)
│   ├── embed_and_search.py
│   ├── gen_similar_examples.py
│   ├── tile_and_dedup.py
│   └── run_vstar.py
│
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
pip install anthropic openai jupyter
```

Set API keys in your shell before launching Jupyter:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-proj-..."   # only needed for comparison notebooks
jupyter lab
```

## Downloading Benchmarks

Each public benchmark has its own download script:

```bash
python data/benchmark/download_chartqa.py
python data/benchmark/download_docvqa.py
python data/benchmark/download_vstar.py
python data/benchmark/download_screenspot.py
# etc.
```

Benchmark images are excluded from this repo (see `.gitignore`). Synthetic datasets are included.
