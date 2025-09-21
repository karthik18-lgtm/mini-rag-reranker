from fastapi import FastAPI
from pydantic import BaseModel
from search import baseline_search, hybrid_rerank, extract_answer

app = FastAPI()

class AskRequest(BaseModel):
    q: str
    k: int = 3
    mode: str = 'hybrid'  # 'baseline' or 'hybrid'

MAX_ANSWER_LENGTH = 100  # characters

@app.post('/ask')
async def ask(request: AskRequest):
    base_results = baseline_search(request.q, request.k)
    if request.mode == 'hybrid':
        contexts = hybrid_rerank(request.q, base_results)
    else:
        contexts = base_results
    
    answer, used_contexts = extract_answer(contexts)
    if answer:
        if len(answer) > MAX_ANSWER_LENGTH:
            answer = answer[:MAX_ANSWER_LENGTH] + "..."
    
    return {
        "answer": answer,
        "contexts": used_contexts,
        "reranker_used": request.mode == "hybrid",
        "abstain": answer is None
    }
@app.get('/')
async def root():
    return {"message": "Mini RAG + Reranker API is running. Use POST /ask to query."}
