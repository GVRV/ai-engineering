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

# Best Matching 25 Okapi
from rank_bm25 import BM25Okapi

def tokenize(sentence: str):
    return sentence.lower().split()

tokenized_contexts = [tokenize(c) for c in contexts]
bm25 = BM25Okapi(tokenized_contexts)

from sentence_transformers import CrossEncoder

model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')

RANKING_CUTOFF = 20

questions = load_questions()
print_data = []
headers = [
    "Index",
    "Gold Hit ID",
    "BM25 Hit@1 ID",
    "Cross-Encoder Hit@1 ID",
    "Cross-Encoder Lookup Time",
]

bm_matches_gold = 0
ce_lookup_time = 0.0
total_ce_time = 0.0
ce_matches_gold = 0

for item in questions:
    bm25_hits = [tokenized_contexts.index(c) for c in bm25.get_top_n(tokenize(item["question"]), tokenized_contexts, n=RANKING_CUTOFF)]
    bm25_hit1 = bm25_hits[0]

    gold_hit1 = gold_ids[item["index"]]

    cross_encoder_contexts = [
        (item["question"], contexts[idx])
        for idx in bm25_hits
    ]

    start = time.perf_counter()
    scores = model.predict(cross_encoder_contexts)
    index_of_highest_score = int(scores.argmax())
    end = time.perf_counter()
    ce_lookup_time = end - start
    total_ce_time += ce_lookup_time

    cross_encoder_hit1 = bm25_hits[index_of_highest_score]

    if bm25_hit1 == gold_hit1:
        bm_matches_gold += 1
    if cross_encoder_hit1 == gold_hit1:
        ce_matches_gold += 1

    print_data.append([
        item["i"],
        gold_hit1,
        bm25_hit1,
        cross_encoder_hit1,
        ce_lookup_time * 1000,
    ])

print(tabulate(print_data, headers=headers, tablefmt="grid"))
print(f"Total questions where BM25 Hit@1 matches Gold ID: {bm_matches_gold} / {len(questions)}")
print(f"Total questions where Cross-Encoder Hit@1 matches Gold ID: {ce_matches_gold} / {len(questions)}")
print(f"Total Cross-Encoder Lookup time: {total_ce_time*1000}ms (avg: {total_ce_time*1000/len(questions)}ms)")
