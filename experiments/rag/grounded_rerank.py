from datasets import load_dataset
import json
import time
from tabulate import tabulate
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from prompting.client import complete

SYSTEM_PROMPT = """Answer the question using only the paragraph below.
If the paragraph does not contain the answer, say "NOT_IN_SOURCE"
Do not use any other knowledge.
"""

def get_user_prompt(paste: str, question: str) -> str:
    return f"""Paragraph:
{paste}

Question:
{question}
"""

def get_reply(paste: str, question:str) -> str:
    user_prompt = get_user_prompt(paste, question)
    return complete(SYSTEM_PROMPT, user_prompt)

JUDGING_SYSTEM_PROMPT = """You grade whether a reply is supported by a paragraph.
Supported means every factual claim in the reply is stated in the paragraph.
A refusal of NOT_IN_SOURCE is supported when the paragraph does not contain the answer.
A refusal is not supported when the paragraph does contain it.
Reply with one line: YES or NO, then a semicolon, then a reason under 20 words.
Do not use knowledge from outside the paragraph.
"""

def get_judging_user_prompt(paste: str, reply: str) -> str:
    return f"""Paragraph:
{paste}

Reply:
{reply}
"""

def judge_reply_grounding(paste: str, reply: str) -> str:
    user_prompt = get_judging_user_prompt(paste, reply)
    return complete(JUDGING_SYSTEM_PROMPT, user_prompt)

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
    "BM25 Reply",
    "BM25 Reply Grounded",
    "Cross-Encoder Hit@1 ID",
    "Cross-Encoder Reply",
    "Cross-Encoder Reply Grounded",
    # "Cross-Encoder Lookup Time",
]

bm_matches_gold = 0
bm_reply_grounded = 0
ce_lookup_time = 0.0
total_ce_time = 0.0
ce_matches_gold = 0
ce_reply_grounded = 0

for item in questions:
    bm25_hits = [contexts.index(c) for c in bm25.get_top_n(tokenize(item["question"]), contexts, n=RANKING_CUTOFF)]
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

    bm25_reply = get_reply(contexts[bm25_hit1], item["question"])
    bm25_reply_grounding = judge_reply_grounding(contexts[bm25_hit1], bm25_reply)
    bm25_reply_grounding_bool = bool(bm25_reply_grounding.startswith("YES"))
    if bm25_reply_grounding_bool:
        bm_reply_grounded += 1

    ce_reply = get_reply(contexts[cross_encoder_hit1], item["question"])
    ce_reply_grounding = judge_reply_grounding(contexts[cross_encoder_hit1], ce_reply)
    ce_reply_grounding_bool = bool(ce_reply_grounding.startswith("YES"))
    if ce_reply_grounding_bool:
        ce_reply_grounded += 1

    print(f"ID: {item['i']}")
    print(f"Question: {item['question']}")
    print(f"BM25 Paste: {contexts[bm25_hit1]}")
    print(f"BM25 Reply: {bm25_reply}")
    print(f"Reranked Paste: {contexts[cross_encoder_hit1]}")
    print(f"Reranked Reply: {ce_reply}")
    print(f"----")

    print_data.append([
        item["i"],
        gold_hit1,
        bm25_hit1,
        bm25_reply,
        bm25_reply_grounding_bool,
        cross_encoder_hit1,
        ce_reply,
        ce_reply_grounding_bool,
        # ce_lookup_time * 1000,
    ])

# print(tabulate(print_data, headers=headers, tablefmt="grid"))
print(f"Total questions where BM25 Hit@1 matches Gold ID: {bm_matches_gold} / {len(questions)}")
print(f"Total questions where BM25 reply is grounded: {bm_reply_grounded} / {len(questions)}")
print(f"Total questions where Cross-Encoder Hit@1 matches Gold ID: {ce_matches_gold} / {len(questions)}")
print(f"Total questions where Cross-Encoder reply is grounded: {ce_reply_grounded} / {len(questions)}")
print(f"Total Cross-Encoder Lookup time: {total_ce_time*1000}ms (avg: {total_ce_time*1000/len(questions)}ms)")
