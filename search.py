import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import faiss
from rank_bm25 import BM25Okapi

SQLITE_DB = 'chunks.db'
EMBED_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

def get_chunk_context(chunk_id):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute('SELECT chunk, doc_title, source_url, chunk_idx FROM chunks WHERE id = ?', (chunk_id,))
    row = c.fetchone()
    conn.close()
    if row:
        return {
            'chunk': row[0],
            'doc_title': row[1],
            'link': row[2],
            'chunk_idx': row[3],
        }
    return None

def baseline_search(query, k=3):
    model = SentenceTransformer(EMBED_MODEL_NAME)
    index = faiss.read_index('chunks.index')
    with open('chunk_ids.json') as f:
        chunk_ids = json.load(f)
    q_embedding = model.encode([query])
    q_embedding = normalize(q_embedding)
    scores, indices = index.search(np.array(q_embedding), k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        chunk_id = chunk_ids[idx]
        context = get_chunk_context(chunk_id)
        if context:
            context['score'] = float(score)
            results.append(context)
    return results

def hybrid_rerank(query, baseline_results, bm25_weight=0.5):
    texts = [r['chunk'] for r in baseline_results]
    tokenized_texts = [t.split() for t in texts]
    bm25 = BM25Okapi(tokenized_texts)
    bm25_scores = bm25.get_scores(query.split())
    reranked = []
    for i, res in enumerate(baseline_results):
        bm25_score = bm25_scores[i]
        combined_score = bm25_weight * bm25_score + (1 - bm25_weight) * res['score']
        entry = res.copy()
        entry['bm25'] = float(bm25_score)
        entry['hybrid_score'] = float(combined_score)
        reranked.append(entry)
    reranked.sort(key=lambda x: x['hybrid_score'], reverse=True)
    return reranked

def extract_answer(contexts, threshold=0.15, max_chars=100):
    if contexts and contexts[0]['hybrid_score'] > threshold:
        short_answer = contexts[0]['chunk'][:max_chars] + "..."
        return short_answer, [contexts[0]]
    return None, contexts

