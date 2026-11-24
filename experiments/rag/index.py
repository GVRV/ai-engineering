import faiss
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

# inner product, exact scan
exact = faiss.IndexFlatIP(384)
exact.add(doc)

# heirarchical navigable small world, approximation
# 32 = M, neighbors per node
hnsw = faiss.IndexHNSWFlat(384, 32)
hnsw.add(doc)

print(exact.ntotal, hnsw.ntotal)  # both should be 2067

questions = load_questions()
total_ip_time = 0
total_hnsw_time = 0
print_data = []
headers = [
    "Index",
    "Gold Hit ID",
    "IP Hit1",
    "IP Time Perf",
    "HNSW Hit1",
    "HNSW Time Perf",
    "Hit1 Matched"
]

for item in questions:
    question = model.encode([item["question"]], normalize_embeddings=True, show_progress_bar=False)
    question_f32 = question.astype("float32")

    # Confirm that our matrix multiplying manual dense inner product
    # search results in the same hit1 as the one from the faiss inner
    # product since both of them are exhaustive searches. If we have the
    # resources, we prefer this as it gives us the best answer.
    dense_scores = question @ doc.T
    dense_hit1 = int(dense_scores.argmax())

    start = time.perf_counter()
    ip_search_result = exact.search(question_f32, 1)
    end = time.perf_counter()
    ip_lookup_time = end - start
    total_ip_time += ip_lookup_time

    ip_hit1 = int(ip_search_result[1][0][0])
    assert dense_hit1 == ip_hit1

    start = time.perf_counter()
    hnsw_search_result = hnsw.search(question_f32, 1)
    end = time.perf_counter()
    hnsw_lookup_time = end - start
    total_hnsw_time += hnsw_lookup_time

    hnsw_hit1 = int(hnsw_search_result[1][0][0])

    print_data.append([
        item["i"],
        gold_ids[item["index"]],
        ip_hit1,
        ip_lookup_time * 1000,
        hnsw_hit1,
        hnsw_lookup_time * 1000,
        ip_hit1 == hnsw_hit1
    ])

print(tabulate(print_data, headers=headers, tablefmt="grid"))
print("Average IP search time (ms):", total_ip_time * 1000 / len(questions))
print("Average HNSW search time (ms):", total_hnsw_time * 1000 / len(questions))