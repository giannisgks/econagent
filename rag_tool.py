import json
from pathlib import Path
import re

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

class RAGTool:
    def __init__(self, catalog_path: str, chroma_path: str, collection_name: str = "arxiv_papers"):
        self.catalog_path = Path(catalog_path)
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        
        # Chunking settings (Aligned with assignment: ~750 tokens)
        self.chunk_size = 3000  # Approx 750 tokens
        self.chunk_overlap = 400 # Approx 100 tokens
        
        # Initialize embedding function
        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Determine base path for resolving relative paths in catalog
        self.base_path = self.catalog_path.parent.parent
        
        # BM25 components
        self.bm25 = None
        self.bm25_docs = [] # Will store the original chunks for BM25 retrieval
        self._initialize_bm25()

    def _initialize_bm25(self):
        """Loads all documents from ChromaDB and initializes BM25 index."""
        count = self.collection.count()
        if count == 0:
            print("ChromaDB is empty. Indexing documents first...")
            self.index_documents()
            count = self.collection.count()
            
        if count > 0:
            # Fetch all documents to build BM25 index
            results = self.collection.get(include=["documents", "metadatas"])
            self.bm25_docs = []
            tokenized_corpus = []
            
            for doc, meta in zip(results["documents"], results["metadatas"]):
                self.bm25_docs.append({
                    "text": doc,
                    "title": meta["title"],
                    "repec_handle": meta["repec_handle"],
                    "authors": meta["authors"],
                    "chunk_idx": meta["chunk_idx"]
                })
                # Simple tokenization: lowercase and alphanumeric
                tokens = re.findall(r'\w+', doc.lower())
                tokenized_corpus.append(tokens)
            
            self.bm25 = BM25Okapi(tokenized_corpus)
            print(f"BM25 index initialized with {len(self.bm25_docs)} documents.")

    def _load_papers(self) -> list[dict]:
        """Loads papers from the catalog.json."""
        if not self.catalog_path.exists():
            print(f"Warning: Catalog file not found at {self.catalog_path}")
            return []
            
        catalog = json.loads(self.catalog_path.read_text())
        papers = []
        for entry in catalog:
            # Handle both relative and direct paths from catalog
            txt_file = self.base_path / entry["txt_path"]
            meta_file = self.base_path / entry["meta_path"]
            
            if not txt_file.exists() or not meta_file.exists():
                # Try fallback if base_path logic fails for some envs
                txt_file = Path(entry["txt_path"])
                meta_file = Path(entry["meta_path"])

            if not txt_file.exists():
                continue
                
            text = txt_file.read_text(encoding="utf-8")
            metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            authors = entry.get("authors", [])
            
            papers.append({
                "repec_handle": entry.get("repec_handle", ""),
                "title": entry.get("title", ""),
                "authors": ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if isinstance(authors, list) else str(authors),
                "text": text,
            })
        return papers

    def _chunk_papers(self, papers: list[dict]) -> list[dict]:
        """Splits papers into smaller chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = []
        for paper in papers:
            pieces = splitter.split_text(paper["text"])
            for i, piece in enumerate(pieces):
                handle = paper.get('repec_handle', 'unknown')
                chunks.append({
                    "id": f"{handle}_chunk_{i}",
                    "text": piece,
                    "repec_handle": handle,
                    "title": paper["title"],
                    "authors": paper["authors"],
                    "chunk_idx": i,
                })
        return chunks

    def index_documents(self):
        """Loads, chunks, and indexes documents into ChromaDB if not already present."""
        papers = self._load_papers()
        if not papers:
            print("No papers loaded. Cannot index.")
            return

        chunks = self._chunk_papers(papers)
        print(f"Indexing {len(chunks)} chunks to ChromaDB...")
        
        # Wipe any partial state before a fresh upsert
        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)

        batch_size = 64
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[
                    {
                        "repec_handle": c["repec_handle"],
                        "title": c["title"],
                        "authors": c["authors"],
                        "chunk_idx": c["chunk_idx"],
                    }
                    for c in batch
                ],
            )
        print(f"Finished indexing {self.collection.count()} chunks.")

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Hybrid Search: Combines Vector Search and BM25 Search."""
        if not self.bm25:
            self._initialize_bm25()
            
        # 1. Vector Search
        vector_results = self.collection.query(query_texts=[query], n_results=top_k)
        vector_hits = []
        if vector_results["documents"] and vector_results["documents"][0]:
            for doc, meta, dist in zip(
                vector_results["documents"][0],
                vector_results["metadatas"][0],
                vector_results["distances"][0],
            ):
                vector_hits.append({
                    "text": doc,
                    "title": meta["title"],
                    "repec_handle": meta["repec_handle"],
                    "authors": meta["authors"],
                    "chunk_idx": meta["chunk_idx"],
                    "score": float(1 - dist), # Similarity score
                    "source": "vector"
                })

        # 2. BM25 Search
        tokenized_query = re.findall(r'\w+', query.lower())
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top K from BM25
        import numpy as np
        top_n_idx = np.argsort(bm25_scores)[-top_k:][::-1]
        bm25_hits = []
        for idx in top_n_idx:
            if bm25_scores[idx] > 0: # Only include if there's a keyword match
                hit = self.bm25_docs[idx].copy()
                hit["score"] = float(bm25_scores[idx])
                hit["source"] = "bm25"
                bm25_hits.append(hit)

        # 3. Combine and Deduplicate (Prioritize Vector but include BM25 gaps)
        combined_hits = {h['repec_handle'] + str(h['chunk_idx']): h for h in vector_hits}
        
        # Add BM25 hits if they aren't already there
        for h in bm25_hits:
            key = h['repec_handle'] + str(h['chunk_idx'])
            if key not in combined_hits:
                combined_hits[key] = h
            else:
                # If already exists, we could boost the score or mark it as "hybrid"
                combined_hits[key]["source"] = "hybrid"
                # Normalize BM25 score slightly to affect ranking if desired
        
        # Return sorted by score (this is a simple merge, could be more complex like RRF)
        final_hits = sorted(combined_hits.values(), key=lambda x: x['score'], reverse=True)
        return final_hits[:top_k]

# --- Example Usage (can be removed later) ---
if __name__ == "__main__":
    tool = RAGTool(
        catalog_path="./economics_data_collection/crypto_papers/catalog.json", 
        chroma_path="./chroma_db"
    )
    
    # Try searching
    print("\\n--- Testing Search ---")
    results = tool.search("How do spiking neural networks handle time?")
    for i, res in enumerate(results):
        print(f"\\nResult {i+1} (Score: {res['score']}):")
        print(f"Source: {res['title']}")
        print(f"Text: {res['text'][:150]}...")
