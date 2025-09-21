import os
import fitz  # PyMuPDF
import sqlite3
import json

DATA_DIR = 'data/industrial-safety-pdfs'
SQLITE_DB = 'chunks.db'
JSON_SOURCES = 'data/sources.json'

def extract_chunks(pdf_path):
    doc = fitz.open(pdf_path)
    text_all = ''.join(page.get_text() for page in doc)
    return [chunk.strip() for chunk in text_all.split("\n\n") if len(chunk.strip()) > 40]

def create_sqlite_table():
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS chunks(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_title TEXT,
        source_url TEXT,
        chunk TEXT,
        chunk_idx INTEGER
    )
    ''')
    conn.commit()
    conn.close()

def ingest_all_chunks():
    create_sqlite_table()
    with open(JSON_SOURCES) as f:
        sources = {s['title']: s['url'] for s in json.load(f)}
    pdf_list = [f for f in os.listdir(DATA_DIR) if f.endswith('.pdf')]
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    for pdf_file in pdf_list:
        title = os.path.splitext(pdf_file)[0]
        chunks = extract_chunks(os.path.join(DATA_DIR, pdf_file))
        for idx, chunk in enumerate(chunks):
            url = sources.get(title, '')
            c.execute('INSERT INTO chunks (doc_title, source_url, chunk, chunk_idx) VALUES (?, ?, ?, ?)',
                      (title, url, chunk, idx))
    conn.commit()
    conn.close()

if __name__ == '__main__':
    ingest_all_chunks()
