# -*- coding: utf-8 -*-
"""
BSS-Graph: Dynamic Knowledge Graph and Future Link Prediction
Enhanced patch edition:
- stronger anti-survey suppression
- new semantic groups: object_method / process_method / observable_method
- harder anti-hub ranking
- capped survey fraction in overall ranking
"""
import pickle

import os
import re
import json
import random
import warnings
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import umap.umap_ as umap
    UMAP_AVAILABLE = True
except Exception:
    UMAP_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
except Exception:
    SENTENCE_TRANSFORMER_AVAILABLE = False

warnings.filterwarnings("ignore")

# ============================================================
# 0. Plot settings
# ============================================================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12

RANDOM_SEED = 1024
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ============================================================
# 1. Config
# ============================================================
DATA_PATH = "data/papers.jsonl"
ONTOLOGY_PATH = "data/ontology_seed.json"
SYNONYM_PATH = "data/normalized_synonyms.json"

OUTPUT_DIR = "outputs"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
GRAPH_DIR = os.path.join(OUTPUT_DIR, "graph")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

for d in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, GRAPH_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

AUTO_TIME_SPLIT = True
TRAIN_END_YEAR = None
TEST_START_YEAR = None
TEST_END_YEAR = None

MIN_TRAIN_PAPERS = 3
MIN_FUTURE_PAPERS = 2
MIN_CONCEPT_FREQ = 1
NEGATIVE_RATIO = 2
TOP_K_CANDIDATES = 100

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# stronger ranking controls
SURVEY_NODE_PENALTY = 0.58
SURVEY_SURVEY_PENALTY = 0.25
HIGH_DEGREE_STRENGTH = 0.38
CENTRALITY_STRENGTH = 0.30

NOVELTY_WEIGHT = 0.30
MODEL_SCORE_WEIGHT = 0.48
DEGREE_PENALTY_WEIGHT = 0.14
CENTRALITY_PENALTY_WEIGHT = 0.08

MAX_APPEARANCES_PER_NODE = 4
TOP_K_PER_GROUP = 20
MAX_SURVEY_EDGES_IN_ALL = 2
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
USE_EMBEDDINGS = True
EMBEDDING_BATCH_SIZE = 64
USE_PROMPT_EMBEDDING = True
EMBEDDING_CACHE_DIR = os.path.join(MODEL_DIR, "embedding_cache")

RUN_EMBEDDING_ABLATION = True
ABLATION_SETTINGS = [
    {
        "name": "structure_only",
        "use_embeddings": False,
        "embedding_model_name": None,
        "use_prompt_embedding": False
    },
    {
        "name": "structure_plus_embedding",
        "use_embeddings": True,
        "embedding_model_name": "all-MiniLM-L6-v2",
        "use_prompt_embedding": True
    }
]

os.makedirs(EMBEDDING_CACHE_DIR, exist_ok=True)

# ============================================================
# 2. Utility
# ============================================================
def clean_text(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def safe_json_load(path, default_obj):
    if not os.path.exists(path):
        return default_obj
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_dataframe(df, path):
    if df is None:
        return
    df.to_csv(path, index=False)

def parse_year(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    m = re.search(r"(19\d{2}|20\d{2})", s)
    if m:
        return int(m.group(1))
    return None

# ============================================================
# 3. Ontology
# ============================================================
def load_ontology_and_synonyms():
    ontology = safe_json_load(ONTOLOGY_PATH, default_obj={
        "Object": ["blue straggler star"],
        "Process": ["mass transfer"],
        "Observable": ["radial velocity"],
        "Survey": ["gaia"],
        "Method": ["spectroscopy"],
        "Goal": ["formation channel"]
    })

    synonyms = safe_json_load(SYNONYM_PATH, default_obj={
        "bss": "blue straggler star"
    })

    ontology = {k: [clean_text(x) for x in v] for k, v in ontology.items()}
    synonyms = {clean_text(k): clean_text(v) for k, v in synonyms.items()}
    return ontology, synonyms

def build_concept_lookup(ontology, synonyms):
    concept_to_type = {}
    phrase_list = []

    for ctype, concepts in ontology.items():
        for c in concepts:
            concept_to_type[c] = ctype
            phrase_list.append(c)

    for k in synonyms.keys():
        phrase_list.append(k)

    phrase_list = sorted(list(set(phrase_list)), key=lambda x: len(x), reverse=True)
    return concept_to_type, phrase_list

# ============================================================
# 4. Load papers
# ============================================================
def load_papers_jsonl(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Corpus file not found: {path}")

    papers = []
    bad_year = 0
    bad_text = 0

    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                print(f"[WARN] Failed to parse line {line_idx}: {e}")
                continue

            paper_id = row.get("paper_id", f"line_{line_idx}")
            title = row.get("title", "")
            abstract = row.get("abstract", row.get("summary", row.get("text", "")))
            year = parse_year(row.get("year", row.get("published", row.get("date", None))))

            if year is None:
                bad_year += 1
                continue

            title = clean_text(title)
            abstract = clean_text(abstract)

            if len(title) == 0 and len(abstract) == 0:
                bad_text += 1
                continue

            papers.append({
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "year": year,
                "authors": row.get("authors", []),
                "keywords": row.get("keywords", [])
            })

    print(f"[DEBUG] Papers skipped due to invalid year: {bad_year}")
    print(f"[DEBUG] Papers skipped due to empty title+abstract: {bad_text}")
    return papers

# ============================================================
# 5. Concept extraction
# ============================================================
def dictionary_extract_concepts(text, phrase_list, synonyms, concept_to_type):
    found = set()
    text = clean_text(text)

    for phrase in phrase_list:
        phrase_norm = clean_text(phrase)
        normalized = synonyms.get(phrase_norm, phrase_norm)

        if normalized not in concept_to_type:
            continue

        pattern = r'(?<!\w)' + re.escape(phrase_norm) + r'(?!\w)'
        if re.search(pattern, text):
            found.add((normalized, concept_to_type[normalized]))
            continue

        if " " in phrase_norm and phrase_norm in text:
            found.add((normalized, concept_to_type[normalized]))

    return list(found)

def extract_concepts_from_paper(paper, phrase_list, synonyms, concept_to_type):
    text = f"{paper.get('title', '')} {paper.get('abstract', '')}"
    return dictionary_extract_concepts(text, phrase_list, synonyms, concept_to_type)

def annotate_corpus_with_concepts(papers, phrase_list, synonyms, concept_to_type, debug_n=10):
    annotated = []
    empty_count = 0

    print("\n[DEBUG] Example concept extraction results:")
    shown = 0

    for p in papers:
        concepts = extract_concepts_from_paper(p, phrase_list, synonyms, concept_to_type)

        if len(concepts) == 0:
            empty_count += 1
        else:
            q = dict(p)
            q["concepts"] = [{"text": c, "type": t} for c, t in concepts]
            annotated.append(q)

        if shown < debug_n:
            print("-" * 80)
            print(f"Paper ID : {p.get('paper_id', 'N/A')}")
            print(f"Year     : {p.get('year', 'N/A')}")
            print(f"Title    : {p.get('title', '')[:140]}")
            print(f"Concepts : {concepts}")
            shown += 1

    print("-" * 80)
    print(f"[DEBUG] Papers with ZERO concepts: {empty_count}/{len(papers)}")
    print(f"[DEBUG] Papers retained with >=1 concept: {len(annotated)}")
    return annotated

# ============================================================
# 6. Concept filtering
# ============================================================
def filter_rare_concepts(annotated_papers, min_freq=1):
    counter = Counter()

    for p in annotated_papers:
        unique_concepts = set([c["text"] for c in p["concepts"]])
        counter.update(unique_concepts)

    print("\n[DEBUG] Top 30 concept frequencies BEFORE filtering:")
    for c, n in counter.most_common(30):
        print(f"{c:35s} {n}")

    allowed = {c for c, n in counter.items() if n >= min_freq}

    filtered = []
    dropped = 0
    for p in annotated_papers:
        concepts = [c for c in p["concepts"] if c["text"] in allowed]
        if len(concepts) >= 1:
            q = dict(p)
            q["concepts"] = concepts
            filtered.append(q)
        else:
            dropped += 1

    print(f"\n[DEBUG] Concepts retained with freq >= {min_freq}: {len(allowed)}")
    print(f"[DEBUG] Papers dropped after filtering: {dropped}")
    print(f"[DEBUG] Papers after filtering: {len(filtered)}")
    return filtered, counter

# ============================================================
# 7. Auto time split
# ============================================================
def auto_choose_time_split(papers, min_train_papers=3, min_future_papers=2):
    years = sorted([p["year"] for p in papers if p.get("year") is not None])
    unique_years = sorted(list(set(years)))

    if len(unique_years) < 2:
        raise RuntimeError("Need at least two distinct years in corpus for temporal split.")

    best_split = None
    best_score = None
    candidates = []

    for split_year in unique_years[:-1]:
        train_count = sum(1 for p in papers if p["year"] <= split_year)
        future_count = sum(1 for p in papers if p["year"] > split_year)

        if train_count < min_train_papers or future_count < min_future_papers:
            continue

        score = abs(train_count - future_count)
        candidates.append((split_year, train_count, future_count, score))

        if best_score is None or score < best_score:
            best_score = score
            best_split = split_year

    print("\n[DEBUG] Candidate time splits:")
    for split_year, train_count, future_count, score in candidates[:20]:
        print(f"split_year={split_year}, train={train_count}, future={future_count}, balance_score={score}")

    if best_split is None:
        mid_idx = len(unique_years) // 2 - 1
        mid_idx = max(0, min(mid_idx, len(unique_years) - 2))
        best_split = unique_years[mid_idx]
        print("[WARN] No split satisfied min_train/min_future thresholds. Using fallback median-like split.")

    train_end_year = best_split
    test_start_year = best_split + 1
    test_end_year = max(unique_years)

    print("\n[DEBUG] Auto-selected time split:")
    print(f"TRAIN_END_YEAR = {train_end_year}")
    print(f"TEST_START_YEAR = {test_start_year}")
    print(f"TEST_END_YEAR = {test_end_year}")

    return train_end_year, test_start_year, test_end_year

# ============================================================
# 8. Graph construction
# ============================================================
def build_temporal_graph(papers):
    G = nx.Graph()
    papers_with_nodes = 0
    papers_with_edges = 0

    for p in papers:
        year = p["year"]
        concepts = list(set([(c["text"], c["type"]) for c in p["concepts"]]))

        if len(concepts) >= 1:
            papers_with_nodes += 1

        for ctext, ctype in concepts:
            if not G.has_node(ctext):
                G.add_node(ctext, type=ctype, count=0, years=[])
            G.nodes[ctext]["count"] += 1
            G.nodes[ctext]["years"].append(year)

        if len(concepts) >= 2:
            papers_with_edges += 1
            for (a, ta), (b, tb) in combinations(concepts, 2):
                if a == b:
                    continue
                if not G.has_edge(a, b):
                    G.add_edge(a, b, weight=0, years=[], first_year=year, last_year=year)
                G[a][b]["weight"] += 1
                G[a][b]["years"].append(year)
                G[a][b]["first_year"] = min(G[a][b]["first_year"], year)
                G[a][b]["last_year"] = max(G[a][b]["last_year"], year)

    print(f"[DEBUG] Papers contributing >=1 node: {papers_with_nodes}")
    print(f"[DEBUG] Papers contributing >=1 edge: {papers_with_edges}")
    return G

def build_graph_until_year(papers, end_year):
    subset = [p for p in papers if p["year"] <= end_year]
    print(f"[DEBUG] build_graph_until_year <= {end_year}: {len(subset)} papers")
    return build_temporal_graph(subset)

def build_graph_between_years(papers, start_year, end_year):
    subset = [p for p in papers if start_year <= p["year"] <= end_year]
    print(f"[DEBUG] build_graph_between_years {start_year}-{end_year}: {len(subset)} papers")
    return build_temporal_graph(subset)

# ============================================================
# 9. Future edge generation
# ============================================================
def get_future_positive_edges(train_graph, future_graph):
    train_edges = set(tuple(sorted(e)) for e in train_graph.edges())
    future_edges = set(tuple(sorted(e)) for e in future_graph.edges())
    return list(future_edges - train_edges)

def sample_negative_edges(train_graph, future_graph, n_samples):
    nodes = list(train_graph.nodes())
    if len(nodes) < 2 or n_samples <= 0:
        return []

    train_edges = set(tuple(sorted(e)) for e in train_graph.edges())
    future_edges = set(tuple(sorted(e)) for e in future_graph.edges())

    negatives = set()
    attempts = 0
    max_attempts = max(1000, 50 * n_samples)

    while len(negatives) < n_samples and attempts < max_attempts:
        u, v = random.sample(nodes, 2)
        e = tuple(sorted((u, v)))
        if e in train_edges or e in future_edges:
            attempts += 1
            continue
        negatives.add(e)
        attempts += 1

    return list(negatives)

# ============================================================
# 10. Features
# ============================================================
def common_neighbors_count(G, u, v):
    try:
        return len(list(nx.common_neighbors(G, u, v)))
    except Exception:
        return 0

def jaccard_coefficient_value(G, u, v):
    try:
        x = list(nx.jaccard_coefficient(G, [(u, v)]))
        return x[0][2] if x else 0.0
    except Exception:
        return 0.0

def adamic_adar_value(G, u, v):
    try:
        x = list(nx.adamic_adar_index(G, [(u, v)]))
        return x[0][2] if x else 0.0
    except Exception:
        return 0.0

def preferential_attachment_value(G, u, v):
    try:
        x = list(nx.preferential_attachment(G, [(u, v)]))
        return x[0][2] if x else 0.0
    except Exception:
        return 0.0

def shortest_path_if_any(G, u, v, cutoff=4):
    try:
        d = nx.shortest_path_length(G, source=u, target=v)
        return d if d <= cutoff else cutoff + 1
    except Exception:
        return cutoff + 1

def node_year_stats(G, node):
    years = G.nodes[node].get("years", [])
    if not years:
        return 0, 0
    return min(years), max(years)

def compute_structural_features(G, edge_list):
    rows = []

    for u, v in edge_list:
        deg_u = G.degree(u) if G.has_node(u) else 0
        deg_v = G.degree(v) if G.has_node(v) else 0
        cn = common_neighbors_count(G, u, v) if G.has_node(u) and G.has_node(v) else 0
        jac = jaccard_coefficient_value(G, u, v) if G.has_node(u) and G.has_node(v) else 0.0
        aa = adamic_adar_value(G, u, v) if G.has_node(u) and G.has_node(v) else 0.0
        pa = preferential_attachment_value(G, u, v) if G.has_node(u) and G.has_node(v) else 0.0
        sp = shortest_path_if_any(G, u, v) if G.has_node(u) and G.has_node(v) else 5
        u_first, u_last = node_year_stats(G, u) if G.has_node(u) else (0, 0)
        v_first, v_last = node_year_stats(G, v) if G.has_node(v) else (0, 0)
        same_type = 0
        if G.has_node(u) and G.has_node(v):
            same_type = int(G.nodes[u].get("type", "") == G.nodes[v].get("type", ""))

        rows.append({
            "u": u,
            "v": v,
            "deg_u": deg_u,
            "deg_v": deg_v,
            "common_neighbors": cn,
            "jaccard": jac,
            "adamic_adar": aa,
            "pref_attach": pa,
            "shortest_path": sp,
            "u_first_year": u_first,
            "u_last_year": u_last,
            "v_first_year": v_first,
            "v_last_year": v_last,
            "same_type": same_type
        })

    return pd.DataFrame(rows)

# ============================================================
# 11. Embeddings
# ============================================================
def get_embedding_model():
    if not SENTENCE_TRANSFORMER_AVAILABLE:
        print("[WARN] sentence-transformers not available. Using deterministic random embeddings.")
        return None
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        print(f"[WARN] Failed to load embedding model: {e}")
        return None

def compute_concept_embeddings(concepts, model):
    if len(concepts) == 0:
        return {}

    if model is None:
        rng = np.random.default_rng(RANDOM_SEED)
        return {c: rng.normal(size=64) for c in concepts}

    vecs = model.encode(concepts, show_progress_bar=True, normalize_embeddings=True)
    return {c: v for c, v in zip(concepts, vecs)}

def add_semantic_features(df_features, embeddings):
    if df_features is None or len(df_features) == 0:
        return df_features

    cos_sims = []
    euclids = []

    for _, row in df_features.iterrows():
        u, v = row["u"], row["v"]
        if u not in embeddings or v not in embeddings:
            cos_sims.append(0.0)
            euclids.append(999.0)
            continue

        eu = embeddings[u]
        ev = embeddings[v]
        cos = float(np.dot(eu, ev) / (np.linalg.norm(eu) * np.linalg.norm(ev) + 1e-12))
        dist = float(np.linalg.norm(eu - ev))

        cos_sims.append(cos)
        euclids.append(dist)

    out = df_features.copy()
    out["embed_cosine"] = cos_sims
    out["embed_euclid"] = euclids
    return out
# ============================================================
# 11. Embeddings
# ============================================================
def get_embedding_model(model_name):
    if model_name is None:
        return None

    if not SENTENCE_TRANSFORMER_AVAILABLE:
        raise ImportError(
            "sentence-transformers is not available. "
            "Please install it with: pip install -U sentence-transformers"
        )

    try:
        print(f"[INFO] Loading embedding model: {model_name}")
        model = SentenceTransformer(model_name)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}")

def make_embedding_cache_path(model_name, use_prompt_embedding):
    safe_model_name = "none" if model_name is None else model_name.replace("/", "_")
    prompt_tag = "prompt" if use_prompt_embedding else "plain"
    return os.path.join(EMBEDDING_CACHE_DIR, f"concept_embeddings_{safe_model_name}_{prompt_tag}.pkl")

def load_cached_embeddings(cache_path):
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                obj = pickle.load(f)
            print(f"[INFO] Loaded cached embeddings from: {cache_path}")
            return obj
        except Exception as e:
            print(f"[WARN] Failed to load embedding cache: {e}")
    return None

def save_cached_embeddings(embeddings, cache_path):
    try:
        with open(cache_path, "wb") as f:
            pickle.dump(embeddings, f)
        print(f"[INFO] Saved embeddings cache to: {cache_path}")
    except Exception as e:
        print(f"[WARN] Failed to save embedding cache: {e}")

def concept_to_prompt(concept):
    return f"In blue straggler star research, the astrophysical concept is: {concept}."

def compute_concept_embeddings(concepts, model, cache_path=None, use_prompt_embedding=True):
    if len(concepts) == 0:
        return {}

    concepts = list(concepts)

    if model is None:
        print("[INFO] Embedding model is None. Returning empty embeddings.")
        return {}

    if cache_path is not None:
        cached = load_cached_embeddings(cache_path)
        if cached is not None:
            cached_keys = set(cached.keys())
            if set(concepts).issubset(cached_keys):
                return {c: cached[c] for c in concepts}

    if use_prompt_embedding:
        texts_to_encode = [concept_to_prompt(c) for c in concepts]
    else:
        texts_to_encode = concepts

    print(f"[INFO] Encoding {len(concepts)} concepts with model")
    vecs = model.encode(
        texts_to_encode,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = {c: np.asarray(v, dtype=float) for c, v in zip(concepts, vecs)}

    if cache_path is not None:
        save_cached_embeddings(embeddings, cache_path)

    return embeddings

def add_semantic_features(df_features, embeddings):
    if df_features is None or len(df_features) == 0:
        return df_features

    out = df_features.copy()

    cos_sims = []
    euclids = []

    for _, row in out.iterrows():
        u, v = row["u"], row["v"]

        if u not in embeddings or v not in embeddings:
            cos_sims.append(0.0)
            euclids.append(999.0)
            continue

        eu = embeddings[u]
        ev = embeddings[v]

        denom = (np.linalg.norm(eu) * np.linalg.norm(ev) + 1e-12)
        cos = float(np.dot(eu, ev) / denom)
        dist = float(np.linalg.norm(eu - ev))

        cos_sims.append(cos)
        euclids.append(dist)

    out["embed_cosine"] = cos_sims
    out["embed_euclid"] = euclids
    return out

# ============================================================
# 12. Dataset assembly
# ============================================================
def assemble_edge_dataset(train_graph, future_graph, embeddings=None, negative_ratio=2):
    positives = get_future_positive_edges(train_graph, future_graph)
    n_pos = len(positives)

    print(f"[DEBUG] Positive future edges: {n_pos}")

    if n_pos == 0:
        return pd.DataFrame(), positives, []

    negatives = sample_negative_edges(train_graph, future_graph, n_samples=n_pos * negative_ratio)
    print(f"[DEBUG] Sampled negative edges: {len(negatives)}")

    pos_df = compute_structural_features(train_graph, positives)
    pos_df["label"] = 1

    neg_df = compute_structural_features(train_graph, negatives)
    neg_df["label"] = 0

    df = pd.concat([pos_df, neg_df], ignore_index=True)

    if embeddings is not None and len(embeddings) > 0:
        df = add_semantic_features(df, embeddings)

    return df, positives, negatives

# ============================================================
# 13. Training (Modified for Unification)
# ============================================================
def get_feature_columns(df):
    exclude = {"u", "v", "label"}
    return [c for c in df.columns if c not in exclude]

def train_and_evaluate(df, model_name="logistic"):
    if df is None or len(df) == 0:
        raise ValueError("Edge dataset is empty.")

    if df["label"].nunique() < 2:
        raise ValueError("Need two classes for training.")

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df["label"].values

    n_samples = len(df)
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())

    print(f"[DEBUG] Training samples: {n_samples}, positives: {n_pos}, negatives: {n_neg}")

    if n_samples < 6:
        raise ValueError(f"Too few samples for train/test split: {n_samples}")

    test_size = 0.30 if n_samples >= 20 else 0.40

    # FIX: Splitting by index ensures we can map predictions back to u, v
    indices = np.arange(n_samples)
    idx_train, idx_test = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=RANDOM_SEED
    )

    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    if model_name == "logistic":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED))
        ])
    elif model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
    else:
        raise ValueError("model_name must be 'logistic' or 'rf'")

    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)

    print("-" * 50)
    print(f"Model: {model_name}")
    print(f"ROC-AUC: {roc:.4f}")
    print(f"PR-AUC : {ap:.4f}")
    print("-" * 50)

    # FIX: Export the exact test set predictions to guarantee Figure 4 match
    df_test = df.iloc[idx_test].copy()
    df_test["y_true"] = y_test
    df_test["y_prob"] = y_prob

    return clf, feature_cols, {"roc_auc": roc, "pr_auc": ap}, df_test

def build_dataset_from_fixed_edges(train_graph, positives, negatives, embeddings=None):
    pos_df = compute_structural_features(train_graph, positives)
    pos_df["label"] = 1
    
    neg_df = compute_structural_features(train_graph, negatives)
    neg_df["label"] = 0
    
    df = pd.concat([pos_df, neg_df], ignore_index=True)
    if embeddings is not None and len(embeddings) > 0:
        df = add_semantic_features(df, embeddings)
        
    return df

# ============================================================
# 14. In-Pipeline Figure 4 Plotting (Ensures 100% Match)
# ============================================================
from sklearn.metrics import roc_curve, precision_recall_curve

def plot_figure4_exact_match(df_log_test, df_rf_test, metrics_log, metrics_rf):
    y_true = df_log_test["y_true"].values  # identical for both
    
    fpr_log, tpr_log, _ = roc_curve(y_true, df_log_test["y_prob"])
    fpr_rf, tpr_rf, _ = roc_curve(y_true, df_rf_test["y_prob"])
    
    prec_log, rec_log, _ = precision_recall_curve(y_true, df_log_test["y_prob"])
    prec_rf, rec_rf, _ = precision_recall_curve(y_true, df_rf_test["y_prob"])
    
    positive_rate = float(np.mean(y_true))
    
    c_log = "#4C78A8"
    c_rf = "#E45756"
    c_base = "#7F7F7F"
    
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), constrained_layout=True)
    
    # --- ROC ---
    ax = axes[0]
    ax.plot(fpr_log, tpr_log, color=c_log, lw=2.2, label=f"Logistic regression (AUC = {metrics_log['roc_auc']:.3f})")
    ax.plot(fpr_rf, tpr_rf, color=c_rf, lw=2.2, label=f"Random forest (AUC = {metrics_rf['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=c_base, lw=1.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.2, ls=":")
    
    # --- PR ---
    ax = axes[1]
    ax.plot(rec_log, prec_log, color=c_log, lw=2.2, label=f"Logistic regression (AP = {metrics_log['pr_auc']:.3f})")
    ax.plot(rec_rf, prec_rf, color=c_rf, lw=2.2, label=f"Random forest (AP = {metrics_rf['pr_auc']:.3f})")
    ax.hlines(positive_rate, 0, 1, ls="--", color=c_base, lw=1.4, label=f"Baseline = {positive_rate:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.2, ls=":")
    
    axes[0].text(-0.16, 1.04, "(a)", transform=axes[0].transAxes, fontsize=12, fontweight="bold")
    axes[1].text(-0.16, 1.04, "(b)", transform=axes[1].transAxes, fontsize=12, fontweight="bold")
    
    fig.savefig(os.path.join(FIG_DIR, "figure4_roc_pr_unified.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "figure4_roc_pr_unified.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved UNIFIED Figure 4 to {FIG_DIR}")

# ============================================================
# 15. Ranking Enhancement (Unchanged, provided for completeness)
# ============================================================
# ... (保留你原来代码里的 generate_candidate_pairs, compute_node_centrality 等所有 14. 步骤函数) ...
# 为了回答精简，假设你这里的 apply_diversity_cap, rank_future_directions 函数都在。
def generate_candidate_pairs(train_graph, top_n_nodes=220):
    nodes_sorted = sorted(train_graph.degree, key=lambda x: x[1], reverse=True)
    nodes = [n for n, d in nodes_sorted[:top_n_nodes]]
    existing = set(tuple(sorted(e)) for e in train_graph.edges())

    candidates = []
    for u, v in combinations(nodes, 2):
        e = tuple(sorted((u, v)))
        if e in existing:
            continue
        candidates.append(e)
    return candidates

def compute_node_centrality(train_graph):
    if train_graph.number_of_nodes() == 0:
        return {}
    try:
        return nx.degree_centrality(train_graph)
    except Exception:
        return {n: 0.0 for n in train_graph.nodes()}

def minmax_scale(series):
    x = np.array(series, dtype=float)
    if len(x) == 0:
        return np.array([])
    xmin, xmax = x.min(), x.max()
    if abs(xmax - xmin) < 1e-12:
        return np.ones_like(x) * 0.5
    return (x - xmin) / (xmax - xmin)

def type_penalty(u_type, v_type):
    if u_type == "Survey" and v_type == "Survey":
        return SURVEY_SURVEY_PENALTY
    if u_type == "Survey" or v_type == "Survey":
        return SURVEY_NODE_PENALTY
    return 1.0

def assign_pair_group(u_type, v_type):
    pair = tuple(sorted([u_type, v_type]))

    if "Survey" in pair:
        return "survey_related"
    if pair == ("Object", "Process"):
        return "object_process"
    if pair == ("Object", "Observable"):
        return "object_observable"
    if pair == ("Method", "Object"):
        return "object_method"
    if pair == ("Goal", "Object"):
        return "object_goal"
    if pair == ("Observable", "Process"):
        return "process_observable"
    if pair == ("Method", "Process"):
        return "process_method"
    if pair == ("Method", "Observable"):
        return "observable_method"
    if pair == ("Object", "Object"):
        return "object_object"
    return "other"

def apply_diversity_cap(df, top_k=20, max_per_node=4, score_col="final_score"):
    if df is None or len(df) == 0:
        return df

    rows = []
    node_count = Counter()

    for _, row in df.sort_values(score_col, ascending=False).iterrows():
        u, v = row["u"], row["v"]
        if node_count[u] >= max_per_node or node_count[v] >= max_per_node:
            continue
        rows.append(row)
        node_count[u] += 1
        node_count[v] += 1
        if len(rows) >= top_k:
            break

    if len(rows) == 0:
        return df.sort_values(score_col, ascending=False).head(top_k).copy()

    return pd.DataFrame(rows).reset_index(drop=True)

def cap_survey_fraction(df, top_k=15, max_survey_edges=2, score_col="final_score"):
    if df is None or len(df) == 0:
        return df

    rows = []
    survey_count = 0

    for _, row in df.sort_values(score_col, ascending=False).iterrows():
        is_survey = (row["pair_group"] == "survey_related")
        if is_survey and survey_count >= max_survey_edges:
            continue
        rows.append(row)
        if is_survey:
            survey_count += 1
        if len(rows) >= top_k:
            break

    if len(rows) == 0:
        return df.sort_values(score_col, ascending=False).head(top_k).copy()

    return pd.DataFrame(rows).reset_index(drop=True)

def rank_future_directions(train_graph, clf, feature_cols, embeddings=None, top_k=100):
    candidates = generate_candidate_pairs(train_graph, top_n_nodes=min(220, train_graph.number_of_nodes()))
    if len(candidates) == 0:
        print("[WARN] No candidate pairs available.")
        return pd.DataFrame()

    cand_df = compute_structural_features(train_graph, candidates)
    if embeddings is not None and len(embeddings) > 0:
        cand_df = add_semantic_features(cand_df, embeddings)

    X = cand_df[feature_cols].values
    raw_scores = clf.predict_proba(X)[:, 1]
    cand_df["model_score"] = raw_scores

    cand_df["u_type"] = cand_df["u"].apply(lambda x: train_graph.nodes[x].get("type", "Unknown"))
    cand_df["v_type"] = cand_df["v"].apply(lambda x: train_graph.nodes[x].get("type", "Unknown"))
    cand_df["pair_group"] = cand_df.apply(lambda r: assign_pair_group(r["u_type"], r["v_type"]), axis=1)

    centrality = compute_node_centrality(train_graph)
    cand_df["u_centrality"] = cand_df["u"].map(lambda x: centrality.get(x, 0.0))
    cand_df["v_centrality"] = cand_df["v"].map(lambda x: centrality.get(x, 0.0))
    cand_df["avg_centrality"] = 0.5 * (cand_df["u_centrality"] + cand_df["v_centrality"])

    cand_df["deg_sum"] = cand_df["deg_u"] + cand_df["deg_v"]
    cand_df["max_deg"] = cand_df[["deg_u", "deg_v"]].max(axis=1)

    max_sp = max(1.0, float(cand_df["shortest_path"].max()))
    cand_df["novelty"] = cand_df["shortest_path"].astype(float) / max_sp

    cand_df["deg_sum_scaled"] = minmax_scale(cand_df["deg_sum"])
    cand_df["max_deg_scaled"] = minmax_scale(cand_df["max_deg"])
    cand_df["centrality_scaled"] = minmax_scale(cand_df["avg_centrality"])

    cand_df["degree_penalty"] = 1.0 - HIGH_DEGREE_STRENGTH * (0.6 * cand_df["deg_sum_scaled"] + 0.4 * cand_df["max_deg_scaled"])
    cand_df["centrality_penalty"] = 1.0 - CENTRALITY_STRENGTH * cand_df["centrality_scaled"]
    cand_df["type_penalty"] = cand_df.apply(lambda r: type_penalty(r["u_type"], r["v_type"]), axis=1)

    cand_df["blended_score"] = (
        MODEL_SCORE_WEIGHT * cand_df["model_score"]
        + NOVELTY_WEIGHT * cand_df["novelty"]
        + DEGREE_PENALTY_WEIGHT * cand_df["degree_penalty"]
        + CENTRALITY_PENALTY_WEIGHT * cand_df["centrality_penalty"]
    )

    cand_df["final_score"] = (
        cand_df["blended_score"]
        * cand_df["type_penalty"]
        * cand_df["degree_penalty"]
        * cand_df["centrality_penalty"]
    )

    ranked = cand_df.sort_values("final_score", ascending=False).head(max(top_k * 5, 300)).reset_index(drop=True)

    ranked = apply_diversity_cap(
        ranked,
        top_k=max(top_k * 2, 120),
        max_per_node=MAX_APPEARANCES_PER_NODE,
        score_col="final_score"
    )

    ranked = cap_survey_fraction(
        ranked,
        top_k=top_k,
        max_survey_edges=MAX_SURVEY_EDGES_IN_ALL,
        score_col="final_score"
    )

    return ranked.reset_index(drop=True)

def split_rankings_by_group(df_ranked):
    groups = {
        "all": df_ranked,
        "object_process": pd.DataFrame(),
        "object_observable": pd.DataFrame(),
        "object_method": pd.DataFrame(),
        "object_goal": pd.DataFrame(),
        "process_observable": pd.DataFrame(),
        "process_method": pd.DataFrame(),
        "observable_method": pd.DataFrame(),
        "object_object": pd.DataFrame(),
        "survey_related": pd.DataFrame(),
        "other": pd.DataFrame()
    }

    if df_ranked is None or len(df_ranked) == 0:
        return groups

    for g in list(groups.keys()):
        if g == "all":
            continue
        sub = df_ranked[df_ranked["pair_group"] == g].copy()
        sub = apply_diversity_cap(
            sub,
            top_k=TOP_K_PER_GROUP,
            max_per_node=max(3, MAX_APPEARANCES_PER_NODE),
            score_col="final_score"
        )
        groups[g] = sub

    return groups

# 为了确保代码直接可用，我把必要的 Ranking 核心留在这里
def generate_candidate_pairs(train_graph, top_n_nodes=220):
    nodes_sorted = sorted(train_graph.degree, key=lambda x: x[1], reverse=True)
    nodes = [n for n, d in nodes_sorted[:top_n_nodes]]
    existing = set(tuple(sorted(e)) for e in train_graph.edges())
    candidates = []
    for u, v in combinations(nodes, 2):
        e = tuple(sorted((u, v)))
        if e not in existing:
            candidates.append(e)
    return candidates

def assign_pair_group(u_type, v_type):
    pair = tuple(sorted([u_type, v_type]))
    if "Survey" in pair: return "survey_related"
    if pair == ("Object", "Process"): return "object_process"
    if pair == ("Object", "Observable"): return "object_observable"
    if pair == ("Method", "Object"): return "object_method"
    if pair == ("Goal", "Object"): return "object_goal"
    if pair == ("Observable", "Process"): return "process_observable"
    if pair == ("Method", "Process"): return "process_method"
    if pair == ("Method", "Observable"): return "observable_method"
    if pair == ("Object", "Object"): return "object_object"
    return "other"

def type_penalty(u_type, v_type):
    if u_type == "Survey" and v_type == "Survey": return SURVEY_SURVEY_PENALTY
    if u_type == "Survey" or v_type == "Survey": return SURVEY_NODE_PENALTY
    return 1.0

def apply_diversity_cap(df, top_k=20, max_per_node=4, score_col="final_score"):
    if df is None or len(df) == 0: return df
    rows = []
    node_count = Counter()
    for _, row in df.sort_values(score_col, ascending=False).iterrows():
        u, v = row["u"], row["v"]
        if node_count[u] >= max_per_node or node_count[v] >= max_per_node: continue
        rows.append(row)
        node_count[u] += 1
        node_count[v] += 1
        if len(rows) >= top_k: break
    if len(rows) == 0: return df.sort_values(score_col, ascending=False).head(top_k).copy()
    return pd.DataFrame(rows).reset_index(drop=True)

def cap_survey_fraction(df, top_k=15, max_survey_edges=2, score_col="final_score"):
    if df is None or len(df) == 0: return df
    rows = []
    survey_count = 0
    for _, row in df.sort_values(score_col, ascending=False).iterrows():
        is_survey = (row["pair_group"] == "survey_related")
        if is_survey and survey_count >= max_survey_edges: continue
        rows.append(row)
        if is_survey: survey_count += 1
        if len(rows) >= top_k: break
    if len(rows) == 0: return df.sort_values(score_col, ascending=False).head(top_k).copy()
    return pd.DataFrame(rows).reset_index(drop=True)

def minmax_scale(series):
    x = np.array(series, dtype=float)
    if len(x) == 0: return np.array([])
    xmin, xmax = x.min(), x.max()
    if abs(xmax - xmin) < 1e-12: return np.ones_like(x) * 0.5
    return (x - xmin) / (xmax - xmin)

def compute_node_centrality(train_graph):
    if train_graph.number_of_nodes() == 0: return {}
    try:
        return nx.degree_centrality(train_graph)
    except:
        return {n: 0.0 for n in train_graph.nodes()}

def rank_future_directions(train_graph, clf, feature_cols, embeddings=None, top_k=100):
    candidates = generate_candidate_pairs(train_graph, top_n_nodes=min(220, train_graph.number_of_nodes()))
    if not candidates: return pd.DataFrame()
    
    cand_df = compute_structural_features(train_graph, candidates)
    if embeddings is not None and len(embeddings) > 0:
        cand_df = add_semantic_features(cand_df, embeddings)
        
    X = cand_df[feature_cols].values
    cand_df["model_score"] = clf.predict_proba(X)[:, 1]
    
    cand_df["u_type"] = cand_df["u"].apply(lambda x: train_graph.nodes[x].get("type", "Unknown"))
    cand_df["v_type"] = cand_df["v"].apply(lambda x: train_graph.nodes[x].get("type", "Unknown"))
    cand_df["pair_group"] = cand_df.apply(lambda r: assign_pair_group(r["u_type"], r["v_type"]), axis=1)
    
    centrality = compute_node_centrality(train_graph)
    cand_df["avg_centrality"] = 0.5 * (cand_df["u"].map(lambda x: centrality.get(x, 0)) + cand_df["v"].map(lambda x: centrality.get(x, 0)))
    cand_df["deg_sum"] = cand_df["deg_u"] + cand_df["deg_v"]
    cand_df["max_deg"] = cand_df[["deg_u", "deg_v"]].max(axis=1)
    
    max_sp = max(1.0, float(cand_df["shortest_path"].max()))
    cand_df["novelty"] = cand_df["shortest_path"].astype(float) / max_sp
    
    cand_df["deg_sum_scaled"] = minmax_scale(cand_df["deg_sum"])
    cand_df["max_deg_scaled"] = minmax_scale(cand_df["max_deg"])
    cand_df["centrality_scaled"] = minmax_scale(cand_df["avg_centrality"])
    
    cand_df["degree_penalty"] = 1.0 - HIGH_DEGREE_STRENGTH * (0.6 * cand_df["deg_sum_scaled"] + 0.4 * cand_df["max_deg_scaled"])
    cand_df["centrality_penalty"] = 1.0 - CENTRALITY_STRENGTH * cand_df["centrality_scaled"]
    cand_df["type_penalty"] = cand_df.apply(lambda r: type_penalty(r["u_type"], r["v_type"]), axis=1)
    
    cand_df["blended_score"] = (MODEL_SCORE_WEIGHT * cand_df["model_score"] + NOVELTY_WEIGHT * cand_df["novelty"] + DEGREE_PENALTY_WEIGHT * cand_df["degree_penalty"] + CENTRALITY_PENALTY_WEIGHT * cand_df["centrality_penalty"])
    cand_df["final_score"] = cand_df["blended_score"] * cand_df["type_penalty"] * cand_df["degree_penalty"] * cand_df["centrality_penalty"]
    
    ranked = cand_df.sort_values("final_score", ascending=False).head(max(top_k * 5, 300)).reset_index(drop=True)
    ranked = apply_diversity_cap(ranked, top_k=max(top_k * 2, 120), max_per_node=MAX_APPEARANCES_PER_NODE, score_col="final_score")
    ranked = cap_survey_fraction(ranked, top_k=top_k, max_survey_edges=MAX_SURVEY_EDGES_IN_ALL, score_col="final_score")
    return ranked.reset_index(drop=True)

def split_rankings_by_group(df_ranked):
    groups = {"all": df_ranked}
    valid_groups = ["object_process", "object_observable", "object_method", "object_goal", "process_observable", "process_method", "observable_method", "object_object", "survey_related", "other"]
    for g in valid_groups:
        sub = df_ranked[df_ranked["pair_group"] == g].copy()
        groups[g] = apply_diversity_cap(sub, top_k=TOP_K_PER_GROUP, max_per_node=max(3, MAX_APPEARANCES_PER_NODE), score_col="final_score")
    return groups

# ============================================================
# 18. MAIN PIPELINE (UNIFIED)
# ============================================================
# ============================================================
# 18. MAIN PIPELINE (UNIFIED)
# ============================================================
def main():
    global TRAIN_END_YEAR, TEST_START_YEAR, TEST_END_YEAR

    print("=" * 80)
    print("BSS-Graph pipeline started (Unified Version)")
    print("=" * 80)

    # 1. Load Data
    ontology, synonyms = load_ontology_and_synonyms()
    concept_to_type, phrase_list = build_concept_lookup(ontology, synonyms)
    papers = load_papers_jsonl(DATA_PATH)
    annotated_papers = annotate_corpus_with_concepts(papers, phrase_list, synonyms, concept_to_type, debug_n=2)
    filtered_papers, concept_counts = filter_rare_concepts(annotated_papers, min_freq=MIN_CONCEPT_FREQ)

    # 2. Time Split & Graph Build
    if AUTO_TIME_SPLIT:
        TRAIN_END_YEAR, TEST_START_YEAR, TEST_END_YEAR = auto_choose_time_split(filtered_papers, MIN_TRAIN_PAPERS, MIN_FUTURE_PAPERS)

    train_graph = build_graph_until_year(filtered_papers, TRAIN_END_YEAR)
    future_graph = build_graph_between_years(filtered_papers, TEST_START_YEAR, TEST_END_YEAR)

    # 3. FIX: Sample positives and negatives EXACTLY ONCE globally!
    print("\n[INFO] Sampling edges to guarantee exact dataset match across all models...")
    positives = get_future_positive_edges(train_graph, future_graph)
    if not positives:
        raise RuntimeError("No positive future edges found.")
    negatives = sample_negative_edges(train_graph, future_graph, n_samples=len(positives) * NEGATIVE_RATIO)
    
    print(f"-> Positive edges: {len(positives)}")
    print(f"-> Negative edges: {len(negatives)}")

    # 4. Ablation Study & Main Model Storage
    results = []
    final_rf_model = None
    final_feat_cols = None
    final_metrics_rf = None
    final_metrics_log = None
    final_embeddings = None

    # 用于存储每个设置的测试集预测结果，以便后续绘图
    test_predictions_by_setting = {}

    for setting in ABLATION_SETTINGS:
        set_name = setting["name"]
        print(f"\n--- Running Setting: {set_name} ---")
        
        if setting["use_embeddings"]:
            model = get_embedding_model(setting["embedding_model_name"])
            cache_path = make_embedding_cache_path(setting["embedding_model_name"], setting["use_prompt_embedding"])
            embeddings = compute_concept_embeddings(list(train_graph.nodes()), model, cache_path, setting["use_prompt_embedding"])
        else:
            embeddings = {}

        df_edges = build_dataset_from_fixed_edges(train_graph, positives, negatives, embeddings)
        
        clf_log, feat_cols_log, metrics_log, df_log_test = train_and_evaluate(df_edges, model_name="logistic")
        clf_rf, feat_cols_rf, metrics_rf, df_rf_test = train_and_evaluate(df_edges, model_name="rf")

        # 保存该设置的测试预测结果
        test_predictions_by_setting[set_name] = {
            "df_log": df_log_test,
            "df_rf": df_rf_test,
            "metrics_log": metrics_log,
            "metrics_rf": metrics_rf,
            "feat_cols": feat_cols_rf,
            "clf_rf": clf_rf,
            "embeddings": embeddings
        }

        results.append({
            "setting": set_name,
            "use_embeddings": setting["use_embeddings"],
            "logistic_roc_auc": metrics_log["roc_auc"],
            "logistic_pr_auc": metrics_log["pr_auc"],
            "rf_roc_auc": metrics_rf["roc_auc"],
            "rf_pr_auc": metrics_rf["pr_auc"]
        })

        # 为每个设置单独绘制 ROC/PR 曲线（文件名包含 setting 名称）
        plot_figure_for_setting(
            df_log_test, df_rf_test, metrics_log, metrics_rf,
            set_name, output_dir=FIG_DIR
        )

        # 保存该设置的测试预测值到 CSV
        pred_out = df_log_test[["u", "v", "y_true", "y_prob"]].rename(columns={"y_prob": "logistic_score"})
        pred_out["rf_score"] = df_rf_test["y_prob"]
        pred_out.to_csv(os.path.join(OUTPUT_DIR, f"test_predictions_{set_name}.csv"), index=False)

        # 保留最终模型（仍使用带嵌入的随机森林）
        if setting["use_embeddings"] == True:
            final_rf_model = clf_rf
            final_feat_cols = feat_cols_rf
            final_metrics_rf = metrics_rf
            final_metrics_log = metrics_log
            final_embeddings = embeddings

        # 可选：生成一个包含四个子图的组合图（2x2）
        plot_combined_figure4(test_predictions_by_setting, output_dir=FIG_DIR)
            
        # --- PLOT FIGURE 4 HERE ---
        print("\n[INFO] Generating unified Figure 4 from exact test split...")
        plot_figure4_exact_match(df_log_test, df_rf_test, metrics_log, metrics_rf)
        
        # Save test predictions for transparency
        pred_out = df_log_test[["u", "v", "y_true", "y_prob"]].rename(columns={"y_prob": "logistic_score"})
        pred_out["rf_score"] = df_rf_test["y_prob"]
        pred_out.to_csv(os.path.join(OUTPUT_DIR, "figure4_test_predictions.csv"), index=False)

    pd.DataFrame(results).to_csv(os.path.join(TABLE_DIR, "embedding_ablation_results.csv"), index=False)

    # 5. Domain-aware Ranking using EXACT RF MODEL
    print("\n[INFO] Ranking candidate future links...")
    df_ranked = rank_future_directions(train_graph, final_rf_model, final_feat_cols, final_embeddings, top_k=TOP_K_CANDIDATES)
    groups = split_rankings_by_group(df_ranked)
    
    for gname, gdf in groups.items():
        if len(gdf) > 0:
            gdf.to_csv(os.path.join(TABLE_DIR, f"top_{gname}.csv"), index=False)

    structure_only_rf_metrics = None
    for res in results:
        if res.get("setting") == "structure_only":
            structure_only_rf_metrics = {
                "roc_auc": res["rf_roc_auc"],
                "pr_auc": res["rf_pr_auc"]
            }
            break

    # 构建最终摘要
    summary = {
        "train_end_year": TRAIN_END_YEAR,
        "test_start_year": TEST_START_YEAR,
        "test_end_year": TEST_END_YEAR,
        "n_train_nodes": train_graph.number_of_nodes(),
        "n_future_positive_edges": len(positives),
        "n_negative_edges": len(negatives),
        "logistic_metrics": final_metrics_log,
        "rf_metrics": final_metrics_rf,          # 结构+嵌入的随机森林
        "structure_only_rf_metrics": structure_only_rf_metrics,  # 新增：结构-only 随机森林
        "selected_model": "random_forest",
        "feature_columns": final_feat_cols
    }
    save_json(summary, os.path.join(OUTPUT_DIR, "model_summary_unified.json"))
    print("\n[INFO] Pipeline Completed Successfully!")
    print(f"Summary saved to {os.path.join(OUTPUT_DIR, 'model_summary_unified.json')}")
def plot_figure_for_setting(df_log_test, df_rf_test, metrics_log, metrics_rf, setting_name, output_dir):
    """为单个消融设置绘制 ROC 和 PR 曲线，并保存为文件。"""
    y_true = df_log_test["y_true"].values
    
    fpr_log, tpr_log, _ = roc_curve(y_true, df_log_test["y_prob"])
    fpr_rf, tpr_rf, _ = roc_curve(y_true, df_rf_test["y_prob"])
    
    prec_log, rec_log, _ = precision_recall_curve(y_true, df_log_test["y_prob"])
    prec_rf, rec_rf, _ = precision_recall_curve(y_true, df_rf_test["y_prob"])
    
    positive_rate = float(np.mean(y_true))
    
    c_log = "#4C78A8"
    c_rf = "#E45756"
    c_base = "#7F7F7F"
    
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), constrained_layout=True)
    
    # ROC
    ax = axes[0]
    ax.plot(fpr_log, tpr_log, color=c_log, lw=2.2, label=f"Logistic regression (AUC = {metrics_log['roc_auc']:.3f})")
    ax.plot(fpr_rf, tpr_rf, color=c_rf, lw=2.2, label=f"Random forest (AUC = {metrics_rf['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=c_base, lw=1.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve ({setting_name})")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.2, ls=":")
    
    # PR
    ax = axes[1]
    ax.plot(rec_log, prec_log, color=c_log, lw=2.2, label=f"Logistic regression (AP = {metrics_log['pr_auc']:.3f})")
    ax.plot(rec_rf, prec_rf, color=c_rf, lw=2.2, label=f"Random forest (AP = {metrics_rf['pr_auc']:.3f})")
    ax.hlines(positive_rate, 0, 1, ls="--", color=c_base, lw=1.4, label=f"Baseline = {positive_rate:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curve ({setting_name})")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.2, ls=":")
    
    axes[0].text(-0.16, 1.04, "(a)", transform=axes[0].transAxes, fontsize=12, fontweight="bold")
    axes[1].text(-0.16, 1.04, "(b)", transform=axes[1].transAxes, fontsize=12, fontweight="bold")
    
    safe_name = setting_name.replace(" ", "_").replace("+", "plus")
    fig.savefig(os.path.join(output_dir, f"figure4_{safe_name}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, f"figure4_{safe_name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved figure for setting '{setting_name}' to {output_dir}")

def plot_combined_figure4(predictions_by_setting, output_dir):
    """将四种设置的 ROC 和 PR 曲线合并到一张 2×2 子图中。"""
    settings = list(predictions_by_setting.keys())
    if len(settings) != 2:  # 本实验只有 structure_only 和 structure_plus_embedding
        print(f"[WARN] Expected 2 settings, got {len(settings)}. Skipping combined plot.")
        return
    
    # 更好的标题映射
    title_map = {
        "structure_only": "Structure only",
        "structure_plus_embedding": "Structure + prompt-based embeddings"
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    # axes[0,0] ROC-structure_only, axes[0,1] PR-structure_only
    # axes[1,0] ROC-structure_plus_embedding, axes[1,1] PR-structure_plus_embedding
    
    for idx, setting in enumerate(settings):
        data = predictions_by_setting[setting]
        y_true = data["df_log"]["y_true"].values
        
        fpr_log, tpr_log, _ = roc_curve(y_true, data["df_log"]["y_prob"])
        fpr_rf, tpr_rf, _ = roc_curve(y_true, data["df_rf"]["y_prob"])
        prec_log, rec_log, _ = precision_recall_curve(y_true, data["df_log"]["y_prob"])
        prec_rf, rec_rf, _ = precision_recall_curve(y_true, data["df_rf"]["y_prob"])
        positive_rate = float(np.mean(y_true))
        
        # ROC 子图
        ax_roc = axes[idx, 0]
        ax_roc.plot(fpr_log, tpr_log, color="#4C78A8", lw=2.2, 
                    label=f"Logistic (AUC={data['metrics_log']['roc_auc']:.3f})")
        ax_roc.plot(fpr_rf, tpr_rf, color="#E45756", lw=2.2, 
                    label=f"RF (AUC={data['metrics_rf']['roc_auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], ls="--", color="#7F7F7F", lw=1.4)
        ax_roc.set_xlim(0, 1); ax_roc.set_ylim(0, 1.02)
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title(f"{title_map.get(setting, setting)} - ROC")
        ax_roc.legend(loc="lower right", frameon=False)
        ax_roc.grid(alpha=0.2, ls=":")
        
        # PR 子图
        ax_pr = axes[idx, 1]
        ax_pr.plot(rec_log, prec_log, color="#4C78A8", lw=2.2,
                   label=f"Logistic (AP={data['metrics_log']['pr_auc']:.3f})")
        ax_pr.plot(rec_rf, prec_rf, color="#E45756", lw=2.2,
                   label=f"RF (AP={data['metrics_rf']['pr_auc']:.3f})")
        ax_pr.hlines(positive_rate, 0, 1, ls="--", color="#7F7F7F", lw=1.4,
                     label=f"Baseline = {positive_rate:.3f}")
        ax_pr.set_xlim(0, 1); ax_pr.set_ylim(0, 1.02)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"{title_map.get(setting, setting)} - PR")
        ax_pr.legend(loc="lower left", frameon=False)
        ax_pr.grid(alpha=0.2, ls=":")
    
    fig.savefig(os.path.join(output_dir, "figure4_combined_settings.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, "figure4_combined_settings.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved combined figure (all settings) to {output_dir}")
if __name__ == "__main__":
    main()

