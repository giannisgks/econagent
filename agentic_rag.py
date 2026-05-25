from typing import TypedDict, List, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
import json

from rag_tool import RAGTool

# --- Configuration ---
OLLAMA_MODEL = "llama3.1:8b" 
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

# Initialize RAG Tool
rag = RAGTool(
    catalog_path="./economics_data_collection/crypto_papers/catalog.json", 
    chroma_path="./chroma_db"
)

# --- Helper Functions ---
def extract_json_list(text: str) -> List[str]:
    """Helper to find and parse a JSON list in text, even if LLM adds chatter."""
    try:
        # Look for the first '[' and last ']'
        start = text.find('[')
        end = text.rfind(']') + 1
        if start != -1 and end > 0:
            json_str = text[start:end]
            return json.loads(json_str)
    except:
        pass
    return []

# --- 1. Define the State ---
class AgentState(TypedDict):
    original_question: str
    messages: Annotated[List[BaseMessage], operator.add] # For chat memory
    queries_to_search: List[str]
    retrieved_documents: List[dict]
    retry_count: int
    evaluation_passed: bool
    is_out_of_scope: bool
    final_answer: str

# --- 2. Define the Nodes ---

def query_analyzer_node(state: AgentState):
    """Agent 1: Guardrail + Query Generation"""
    print(f"\n--- [Query Analyzer] Analyzing: '{state['original_question']}' ---")
    
    guardrail_prompt = f"""You are a specialized economics research gatekeeper.
Is the following question related to economics, finance, banking, or cryptocurrency?
Question: "{state['original_question']}"

Respond with ONLY 'YES' or 'NO'."""
    
    is_relevant = llm.invoke([HumanMessage(content=guardrail_prompt)]).content.strip().upper()
    
    if "NO" in is_relevant:
        return {"is_out_of_scope": True, "final_answer": "I am a specialized economics assistant. I can only answer questions related to finance, banking, and crypto research."}

    prompt = f"""Breakdown the user's question into 1 or 2 specific search queries for a vector database of economics papers.
Question: "{state['original_question']}"
Output ONLY a JSON list of strings."""

    response = llm.invoke([HumanMessage(content=prompt)])
    raw_queries = extract_json_list(response.content) or [state['original_question']]
    
    # Ensure all queries are strings (sometimes models return dicts)
    queries = []
    for q in raw_queries:
        if isinstance(q, dict):
            queries.append(next(iter(q.values())) if q.values() else str(q))
        else:
            queries.append(str(q))
            
    return {"queries_to_search": queries, "is_out_of_scope": False}

def retriever_evaluator_node(state: AgentState):
    if state.get("is_out_of_scope"): return state
    
    print(f"--- [Retriever & Evaluator] Attempt {state.get('retry_count', 0) + 1} ---")
    all_hits = []
    for query in state['queries_to_search']:
        hits = rag.search(query, top_k=3)
        all_hits.extend(hits)
        
    unique_hits = {h['repec_handle']: h for h in all_hits}.values()
    docs = list(unique_hits)
    
    if not docs:
        return {"retrieved_documents": [], "evaluation_passed": False, "retry_count": state.get('retry_count', 0) + 1}

    context_preview = "\n".join([f"- TITLE: {d['title']}\n  CONTENT: {d['text']}" for d in docs])
    eval_prompt = f"""Does the information below contain ANY info to help answer: "{state['original_question']}"?
Context:
{context_preview}
Reply exactly: YES or NO."""

    eval_response = llm.invoke([HumanMessage(content=eval_prompt)]).content.strip().upper()
    return {"retrieved_documents": docs, "retry_count": state.get('retry_count', 0) + 1, "evaluation_passed": "YES" in eval_response}

def synthesizer_node(state: AgentState):
    if state.get("is_out_of_scope"): return state
    
    print("--- [Synthesizer] Generating final answer ---")
    
    if not state.get('retrieved_documents'):
         return {"final_answer": "I'm sorry, but I couldn't find any relevant research papers in my database to answer your question accurately."}

    passages = [f"TITLE: {h['title']}\n[ID: {h['repec_handle']}]\n{h['text']}" for h in state['retrieved_documents']]
    context = "\n\n".join(passages)
    
    prompt = f"""You are an economics research assistant. 
Your primary goal is to answer the user's question using ONLY the provided research paper abstracts.

STRICT INSTRUCTIONS:
1. If the context does not contain enough information to provide a clear and accurate answer, you MUST explicitly state: "I'm sorry, but the provided research papers do not contain enough information to answer this question."
2. DO NOT make up information or use outside knowledge.
3. If relevant information is found, summarize the findings and cite the paper using its ID, e.g., [ID: repec:123].
4. Maintain a professional academic tone.

Context:
{context}

Question: {state['original_question']}
Answer:"""

    response = llm.invoke(state['messages'] + [HumanMessage(content=prompt)])
    return {"final_answer": response.content, "messages": [HumanMessage(content=state['original_question']), response]}

# --- 3. Logic & Build ---

def should_continue(state: AgentState):
    if state.get("is_out_of_scope"): return "end"
    if state.get("evaluation_passed") or state.get("retry_count", 0) >= 2: return "synthesizer"
    return "retriever_evaluator"

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("retriever_evaluator", retriever_evaluator_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "query_analyzer")
    workflow.add_conditional_edges("query_analyzer", lambda x: "end" if x.get("is_out_of_scope") else "retriever_evaluator", {"end": END, "retriever_evaluator": "retriever_evaluator"})
    workflow.add_conditional_edges("retriever_evaluator", should_continue, {"retriever_evaluator": "retriever_evaluator", "synthesizer": "synthesizer", "end": END})
    workflow.add_edge("synthesizer", END)

    return workflow.compile(checkpointer=MemorySaver())

# --- 5. Run a Test ---
if __name__ == "__main__":
    app = build_graph()
    
    initial_state = {
        "original_question": "What is Bitcoin?",
        "queries_to_search": [],
        "retrieved_documents": [],
        "retry_count": 0,
        "evaluation_passed": False,
        "final_answer": ""
    }
    
    print(f"Starting Agentic RAG Pipeline with {OLLAMA_MODEL}...\\n")
    
    # Run the graph with a thread_id (required for memory)
    config = {"configurable": {"thread_id": "test_run"}}
    final_state = app.invoke(initial_state, config=config)
    
    print("\\n=======================================================")
    print("FINAL ANSWER:")
    print("=======================================================")
    print(final_state["final_answer"])
