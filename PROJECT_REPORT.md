# Project Report: Agentic RAG for Economics

This document outlines the design, implementation, and evaluation of an AI-powered academic assistant for the field of economics.

This project is built upon a base code repository provided by the course professor, which includes foundational scripts for RAG pipelines and LLM interaction.

## 1. System Architecture
The system is implemented as a state-based graph using **LangGraph**. It consists of three main nodes:
- **Query Analyzer:** Decomposes user questions into optimized search terms.
- **Retriever & Evaluator:** Fetches document chunks from ChromaDB and uses an LLM-based evaluator to check for relevance, with a retry mechanism.
- **Synthesizer:** Generates the final answer using only the validated context, including inline citations.

The workflow is managed by a conditional edge that decides whether to retry retrieval or proceed to synthesis based on the evaluator's output and a retry limit.

## 2. Data Collection

The project requires a corpus of topic-specific academic papers. The chosen domain is **Economics**.

### API Selection
After reviewing the options, the **RePEc/IDEAS API** was selected for data collection. While it does not offer a direct keyword search, it provides a structured way to access a vast collection of economics research. An access code was requested and obtained from the RePEc maintainers.

### Collection Strategy
The data collection process is implemented in the `economics_data_collection/fetch_papers.ipynb` notebook and follows a three-step workflow:

1.  **JEL Code Identification:** The process begins by manually identifying relevant [JEL (Journal of Economic Literature) codes](https://www.aeaweb.org/econlit/jelCodes.php) corresponding to the desired economic sub-field.
2.  **Fetch Paper Handles:** The API's `getrecentjel` function is called with a specific JEL code. This returns a list of the 25 most recent paper "handles" (unique RePEc IDs) for that category. This step is repeated with several related JEL codes to build a sufficiently large and diverse list of candidates.
3.  **Fetch Paper Details:** The script then iterates through the list of unique handles and calls the `getref` function for each one. This function returns detailed bibliographic data for the paper, including the title, authors, and, most importantly, the **abstract**. The abstract is extracted and saved as a `.txt` file, which forms the basis of the RAG pipeline's knowledge corpus.

This method allows for the programmatic creation of a focused, high-quality dataset for the project.

### Results of Data Collection
The data collection script was successfully executed on May 23, 2026. A total of **74 academic papers** related to cryptocurrencies and blockchain were retrieved using JEL codes **E42** (Monetary Systems), **G21** (Banks), and **L86** (Information and Internet Services). The collected data includes:
- **Full abstracts** saved as text files for the RAG pipeline.
- **Detailed metadata** (title, authors, date, handles) saved as JSON files.
- A **catalog.json** file acting as a central index for the system.

## 3. RAG Pipeline and Design Choices

The RAG pipeline is implemented in `rag_tool.py` as a reusable tool for the agents.

### Implementation Details
- **Hybrid Search:** Combines **Vector Search** (ChromaDB) with **Keyword Search (BM25)**. This ensures that the system catches specific academic terms even if the embeddings are slightly off.
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (local).
- **Vector Store:** `ChromaDB` (persistent).
- **Chunking Strategy:** `RecursiveCharacterTextSplitter` with a chunk size of 3000 characters (~750 tokens) and an overlap of 400 characters (~100 tokens), aligned with assignment recommendations for optimal context preservation.
- **Deduplication:** Papers are indexed using their unique **RePEc handles** to prevent duplicate entries and ensure correct citations.

## 4. Agent Implementation

The system is built using **LangGraph**, which manages the state and the flow between three specialized agents.

### 4.1. Query Analyzer
- **Logic:** Uses the `llama3.1:8b` model to analyze the user's question. If the question is complex, it breaks it down into multiple specific search queries to improve retrieval accuracy.
- **Output:** A JSON list of optimized search strings.

### 4.2. Retriever & Evaluator
- **Logic:** Executes a hybrid search for each query. It evaluates the relevance of document chunks by providing the LLM with the **Full Text** and the **Paper Title**.
- **Loop:** If the evaluation fails, the system loops back for retries.

### 4.3. Synthesizer
- **Logic:** Generates a final answer using the validated context and titles. It is instructed to summarize research findings rather than just extracting text.

### 4.4. Web Interface
- **Technology:** Built with **FastAPI** (Backend) and a modern **Glassmorphic UI** (Frontend) using Tailwind CSS and frosted-glass effects.
- **User Experience:** Provides a clean, responsive interface for interacting with the agentic pipeline without using the terminal.

## 5. Evaluation

The system was tested with the question: *"What is the impact of central bank digital currencies (CBDC) on banks?"*

### Results
The system successfully:
1.  **Analyzed the query** into "central bank digital currency effect on banking" and "cbdc impact on traditional banking system".
2.  **Retrieved relevant papers** from the local database, specifically identifying research on bank net interest margins and profitability.
3.  **Evaluated the results** as relevant on the first attempt.
4.  **Synthesized a final answer** with an inline citation: *"According to [ID: repec:eee:reveco:v:108:y:2026:i:c:s1059056026002947], a more positive stance by central banks toward CBDCs can affect bank profitability."*

The logs confirmed that the "anti-hallucination" logic is working, as the model correctly cited the specific RePEc handle provided in the context.

## 6. Challenges Encountered

### 6.1. Small Model "Over-Caution"
Early in development, the `llama3.1:8b` model frequently responded with "I don't know," even when relevant papers were found. This was due to its strict adherence to anti-hallucination instructions combined with limited reasoning capabilities. 
- **Solution:** We optimized the prompt to clarify that the model is reviewing **Academic Abstracts** and should summarize research findings rather than looking for exact string matches.

### 6.2. Context Truncation in Evaluation
We discovered that the evaluator node was only receiving the first 250 characters of each paper, causing it to miss critical context located later in the abstract.
- **Solution:** We expanded the evaluator's context to the full 500-character chunk and, crucially, included the **Paper Title** in the evaluation prompt, which significantly improved relevance scores.

### 6.3. Semantic Retrieval Gaps
Vector embeddings sometimes failed to retrieve papers with highly specific economic terminology (e.g., "NSFR" or "CBDC profitability") if those terms weren't globally prominent in the embedding space.
- **Solution:** We implemented **Hybrid Search**, combining ChromaDB's semantic retrieval with **BM25 keyword matching**. This ensures that exact technical terms are always caught, providing a safety net for the vector search.

## 7. Future Work
- **PDF Integration:** Moving beyond abstracts to full-text PDF parsing using the established ArXiv extraction logic.
- **Quantitative Benchmarking:** Implementing a RAGAS-based evaluation framework to measure faithfulness and relevance across a larger golden dataset.
- **Multi-modal Agents:** Expanding the agentic graph to handle data visualization (e.g., generating charts from economic indicators).
