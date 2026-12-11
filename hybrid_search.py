import json
import re

from rank_bm25 import BM25Okapi

from pdf_reader import embedding, get_collection

# --------------------------------------------------
# Step 1: Load every chunk from ChromaDB.
# BM25 needs the text of ALL chunks to build its index.
# --------------------------------------------------

collection = get_collection()
stored = collection.get(include=["documents", "metadatas"])

ids = stored["ids"]
docs = stored["documents"]
metadatas = stored["metadatas"]

# Lookups so we can turn a chunk id back into its text / metadata
text_by_id = dict(zip(ids, docs))
meta_by_id = dict(zip(ids, metadatas))


# --------------------------------------------------
# Step 2: Tokenize + build the BM25 (keyword) index.
# \w+ keeps letters, digits AND underscores, so "ERR_4021"
# stays ONE token ("err_4021") and can be matched exactly.
# --------------------------------------------------

def tokenize(text):
    return re.findall(r"\w+", text.lower())


bm25 = BM25Okapi([tokenize(doc) for doc in docs])


# --------------------------------------------------
# Step 3: Keyword ranking (BM25).
# Scores every chunk by how well its WORDS match the question,
# then returns chunk ids, best first.
# --------------------------------------------------

def bm25_rank(question, n=10):
    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in order[:n]]


# --------------------------------------------------
# Step 4: Vector ranking (embeddings).
# Finds chunks by MEANING. Same return type as bm25_rank:
# a list of chunk ids, best first.
# --------------------------------------------------

def vector_rank(question, n=10):
    result = collection.query(
        query_embeddings=embedding([question]),
        n_results=n,
    )
    return result["ids"][0]


# --------------------------------------------------
# Step 5: Merge both rankings with Reciprocal Rank Fusion.
# Every chunk earns 1 / (k + rank) from each list it appears in,
# and the points are added up. A chunk that ranks well in BOTH
# lists wins. We use ranks (not raw scores) because BM25 scores
# and cosine scores are on different scales.
# --------------------------------------------------

def rrf(rank_lists, k=60):
    scores = {}

    for ranked in rank_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


def hybrid_rank(question):
    return rrf([vector_rank(question), bm25_rank(question)])


# Same shape rag.py's retrieve() returns, so it can be swapped in later.
def hybrid_retrieve(question, top_k=3):
    return [
        {
            "text": text_by_id[chunk_id],
            "source": meta_by_id[chunk_id]["source"],
            "page": meta_by_id[chunk_id]["page"],
        }
        for chunk_id in hybrid_rank(question)[:top_k]
    ]


# --------------------------------------------------
# Step 6: Evaluate vector vs BM25 vs hybrid
# on the same questions in eval_questions.json.
# --------------------------------------------------

def evaluate(name, rank_fn, data, k=3):
    ranks = []

    for q in data:
        top_ids = rank_fn(q["question"])[:k]

        rank = None
        for position, chunk_id in enumerate(top_ids, start=1):
            if q["phrase"] in text_by_id[chunk_id]:
                rank = position
                break

        ranks.append(rank)

    total = len(ranks)
    hits = sum(1 for r in ranks if r is not None)
    mrr = sum(1 / r if r else 0 for r in ranks) / total

    print(f"{name:<7} Recall@{k} = {hits}/{total}   MRR = {mrr:.3f}")


if __name__ == "__main__":
    data = json.load(open("eval_questions.json"))

    print(f"Chunks loaded: {len(ids)}\n")
    evaluate("vector", vector_rank, data)
    evaluate("bm25", bm25_rank, data)
    evaluate("hybrid", hybrid_rank, data)
