import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import faiss

SQLITE_DB = 'chunks.db'
EMBED_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

def build_embedding_index():
    model = SentenceTransformer(EMBED_MODEL_NAME)
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute('SELECT id, chunk FROM chunks')
    all_chunks = c.fetchall()
    conn.close()

    chunk_ids = [item[0] for item in all_chunks]
    chunk_texts = [item[1] for item in all_chunks]

    embeddings = model.encode(chunk_texts, show_progress_bar=True)
    embeddings = normalize(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.array(embeddings))

    faiss.write_index(index, 'chunks.index')

    with open('chunk_ids.json', 'w') as f:
        json.dump(chunk_ids, f)

if __name__ == '__main__':
    build_embedding_index()
