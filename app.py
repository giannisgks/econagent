from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
import uuid

# Import the existing agentic graph logic
from agentic_rag import build_graph

app = FastAPI(title="Economics Academic Assistant")

# Build the LangGraph app once
rag_app = build_graph()

class QuestionRequest(BaseModel):
    question: str
    session_id: str = "default_session"

@app.post("/ask")
async def ask_question(req: QuestionRequest):
    # LangGraph config for session persistence
    config = {"configurable": {"thread_id": req.session_id}}
    
    initial_state = {
        "original_question": req.question,
        "messages": [],
        "queries_to_search": [],
        "retrieved_documents": [],
        "retry_count": 0,
        "evaluation_passed": False,
        "is_out_of_scope": False,
        "final_answer": ""
    }
    
    # Run the graph with config
    final_state = rag_app.invoke(initial_state, config=config)
    
    # Package documents for citation lookups on frontend
    docs_metadata = {
        h['repec_handle']: {"title": h['title'], "text": h['text']}
        for h in final_state.get("retrieved_documents", [])
    }
    
    return {
        "answer": final_state["final_answer"],
        "docs": docs_metadata,
        "is_out_of_scope": final_state.get("is_out_of_scope", False)
    }

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("static/index.html", "r") as f:
        return f.read()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
