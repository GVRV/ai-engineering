from datasets import load_dataset
import json
import time
from tabulate import tabulate

def load_questions():
    with open('./runs/audit20.jsonl', 'r') as f:
        lines = f.readlines()

    questions = []

    for l in lines:
        questions.append(json.loads(l))

    return questions


ds = load_dataset("rajpurkar/squad", split="validation")
# print(len(ds))
# print(ds[0].keys())
# print(ds[0]["question"])
# print(ds[0]["context"][:400])
# print(ds[0]["answers"])

contexts = list(dict.fromkeys(ds["context"]))
# print("questions", len(ds), "unique contexts", len(contexts))

index = {c: i for i, c in enumerate(contexts)}
gold_ids = [index[row["context"]] for row in ds]

# Random spot check
import random
r_index = random.randint(0, len(ds) - 1)
assert gold_ids[r_index] == index[ds[r_index]["context"]]

from sentence_transformers import SentenceTransformer
import numpy as np

# Embed all of the corpus
model = SentenceTransformer("all-MiniLM-L6-v2")
# Shape (n_contexts, n_embeddings) = (2067, 384)
doc = model.encode(contexts, normalize_embeddings=True, show_progress_bar=True)

# doc: float32 array, shape (2067, 384), rows L2-normalized
doc = doc.astype("float32")

# Best Matching 25 Okapi
from rank_bm25 import BM25Okapi

def tokenize(sentence: str):
    return sentence.lower().split()

tokenized_contexts = [tokenize(c) for c in contexts]
tokenized_contexts_lookup =
bm25 = BM25Okapi(tokenized_contexts)

# Reciproval rank fusion
FUSION_RANKING_CUTOFF = 20
def rrf(scores, ranked_ids, k=60):
    for rank, pid in enumerate(ranked_ids, start=1):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return scores

questions = load_questions()
print_data = []
headers = [
    "Index",
    "Gold Hit ID",
    "Dense Hit@1 ID",
    "BM25 Hit@1 ID",
    "RRF Hit@1 ID",
]

dense_matches_gold = 0
bm_matches_gold = 0
rrf_matches_gold = 0

for item in questions:
    question = model.encode([item["question"]], normalize_embeddings=True, show_progress_bar=False)
    dense_scores = question @ doc.T
    dense_hits = [int(score) for score in (-dense_scores[0]).argsort()[:FUSION_RANKING_CUTOFF]]
    dense_hit1 = dense_hits[0]

    bm25_hits = [contexts.index(c) for c in bm25.get_top_n(tokenize(item["question"]), contexts, n=FUSION_RANKING_CUTOFF)]
    bm25_hit1 = bm25_hits[0]

    gold_hit1 = gold_ids[item["index"]]

    if bm25_hit1 == gold_hit1:
        bm_matches_gold += 1
        if bm25_hit1 != dense_hit1:
            print(f"{item} processed by BM25 not by Dense")
    if dense_hit1 == gold_hit1:
        dense_matches_gold += 1
        if bm25_hit1 != dense_hit1:
            print(f"{item} processed by Dense not by BM25")

    scores = {}
    rrf(scores, dense_hits)
    rrf(scores, bm25_hits)
    fusion_hit1 = max(scores, key=scores.get)

    if fusion_hit1 == gold_hit1:
        rrf_matches_gold += 1

    print_data.append([
        item["i"],
        gold_hit1,
        dense_hit1,
        bm25_hit1,
        fusion_hit1,
    ])

print(tabulate(print_data, headers=headers, tablefmt="grid"))
print(f"Total questions where Dense Hit@1 matches Gold ID: {dense_matches_gold} / {len(questions)}")
print(f"Total questions where BM25 Hit@1 matches Gold ID: {bm_matches_gold} / {len(questions)}")
print(f"Total questions where RRF Hit@1 matches Gold ID: {rrf_matches_gold} / {len(questions)}")
