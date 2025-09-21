import json
import csv
import requests

API_URL = 'http://127.0.0.1:8000/ask'
QUESTIONS_FILE = 'data/questions.json'
OUTPUT_CSV = 'api_test_results.csv'

def run_all_questions():
    with open(QUESTIONS_FILE, 'r') as f:
        questions = json.load(f)

    results = []
    for qobj in questions:
        q = qobj['q']
        qid = qobj.get('id', '')
        payload = {'q': q, 'k': 3, 'mode': 'hybrid'}
        response = requests.post(API_URL, json=payload)
        data = response.json()

        answer = data.get('answer') or ''
        abstain = data.get('abstain', False)
        reranker_used = data.get('reranker_used', False)

        results.append({
            'Question ID': qid,
            'Query': q,
            'Answer': answer,
            'Reranker Used': reranker_used,
            'Abstain': abstain
        })

    # Write to CSV
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['Question ID', 'Query', 'Answer', 'Reranker Used', 'Abstain'])
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print(f"Results written to {OUTPUT_CSV}")

if __name__ == '__main__':
    run_all_questions()
