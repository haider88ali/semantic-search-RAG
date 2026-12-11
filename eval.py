import json
from pdf_reader import embedding, get_collection

data=json.load(open("eval_questions.json"))

collection = get_collection()

ranks=[]
for q in data:

    res = collection.query(query_embeddings=embedding([q["question"]]), n_results=3)
    docs = res["documents"][0]       # list of 3 chunk texts

    rank=None
    te=""
    for position,text in enumerate(docs,start=1):
        if q["phrase"] in text:
            rank = position
            te=text
            break

    ranks.append(rank)

    if rank != 1: # show only the interesting cases
        print(f"rank={rank}  {q['question']}")

total = len(ranks)

# Recall@3: how many questions found the right chunk at all?
hits = sum(1 for r in ranks if r is not None)
recall = hits / total

# MRR: average of 1/rank, counting 0 when not found
mrr = sum(1 / r if r else 0 for r in ranks) / total

print(f"Recall@3 = {hits}/{total} = {recall:.2f}")
print(f"MRR      = {mrr:.3f}")       