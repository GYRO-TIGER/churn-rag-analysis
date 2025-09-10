from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.rag.ingest import build_index
from src.rag.query import answer_question
import uvicorn


app = FastAPI(title='Churn RAG Assistant API')

class QueryRequest(BaseModel):
    question: str

@app.post('/query')
async def query_endpoint(req: QueryRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail='Empty question')
    ans = answer_question(q)
    return {'answer': ans}

@app.post('/reindex')
async def reindex_endpoint():
    try:
        build_index()
        return {'status': 'ok', 'message': 'reindex started/completed'}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get('/health')
async def health():
    return {'status': 'ok'}

if __name__ == '__main__':
    uvicorn.run('src.app:app', host='0.0.0.0', port=8080, reload=True)