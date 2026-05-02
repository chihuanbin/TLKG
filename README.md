# BSS-Graph: Temporal Literature Knowledge Graph for Blue Straggler Star Research

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**BSS-Graph** is a Python pipeline that builds a temporal knowledge graph from scientific literature on **Blue Straggler Stars (BSS)**. It extracts domain concepts (objects, processes, observables, methods, surveys, goals) from paper titles and abstracts, constructs a time‑resolved co‑occurrence graph, and performs **future‑link prediction** to identify emerging research directions.

The pipeline combines graph‑structural features (common neighbors, Adamic‑Adar, shortest paths, etc.) with prompt‑based semantic embeddings (sentence‑transformers) and uses machine learning (logistic regression / random forest) to forecast which concept pairs will appear together in future literature. Domain‑aware ranking and ontology‑type grouping make the predictions interpretable for astrophysicists.

---

## Features

- **Ontology‑guided concept extraction** – uses a lightweight domain ontology and synonym normalization.
- **Temporal graph construction** – splits literature into training (past) and future periods.
- **Future‑link prediction** – supervised classification of absent‑but‑emerging concept pairs.
- **Structural features** – common neighbors, Jaccard, Adamic‑Adar, preferential attachment, shortest path, node degrees, temporal attributes.
- **Semantic embeddings** – prompt‑based encoding of concepts using `all-MiniLM-L6-v2` (optional, can be disabled).
- **Ablation studies** – compare structure‑only vs. structure+embedding settings automatically.
- **Domain‑aware ranking** – penalizes survey hubs, enforces diversity, and groups predictions by semantic type (e.g., object‑observable, process‑method).
- **Output generation** – saves performance metrics, ranked candidate links, tables, and publication‑ready ROC/PR curves.



---

## Requirements

- Python 3.8+
- Packages listed in `requirements.txt` (see below)

### Dependencies

```txt
numpy
pandas
networkx
scikit-learn
matplotlib
sentence-transformers
umap-learn          # optional, for visualisation

The script will:

Load and parse the papers, ontology, and synonyms.
Extract concepts from titles/abstracts via dictionary matching.
Filter rare concepts (frequency < MIN_CONCEPT_FREQ = 1 by default).
Automatically choose a temporal split (training ≤ 2009, future 2010‑2025) or set manually.
Build training graph and future graph.
Sample positive (emerging) and negative (never appear) edges.
For each ablation setting (structure‑only / structure+embedding):

Compute structural features.
(Optionally) compute prompt‑based concept embeddings.
Train and evaluate logistic regression and random forest.
Save test predictions and draw ROC/PR curves.
Select the random forest from the full‑feature setting for final ranking.
Generate candidate future links and rank them using domain‑aware criteria.
Save all results to outputs/.
Configuration

Modify the parameters at the top of bss_graph_pipeline_v2.py:

Variable	Description	Default
AUTO_TIME_SPLIT	Automatically choose train/future split	True
MIN_CONCEPT_FREQ	Minimum occurrences to keep a concept	1
NEGATIVE_RATIO	Ratio of negative to positive samples	2
TOP_K_CANDIDATES	Number of final ranked links	100
USE_EMBEDDINGS	Enable semantic features	True
EMBEDDING_MODEL_NAME	Sentence‑transformer model	"all-MiniLM-L6-v2"
RUN_EMBEDDING_ABLATION	Compare structure‑only vs full	True
Ranking weights (e.g., MODEL_SCORE_WEIGHT, NOVELTY_WEIGHT, etc.)
