# 🎬 Knowledge Graph-Augmented Movie Recommendation System (CAG + LLM)

An intelligent, context-aware movie recommendation engine that combines **Graph Knowledge Bases**, **Semantic Vector Embeddings**, **SpaCy NLP entity extraction**, and **Local Large Language Models (Ollama Llama 3.2)** for explainable movie recommendations.

---

## 🌟 Architecture & Workflow

The system implements **Cache-Augmented Generation (CAG) & Knowledge Graph RAG**:

```mermaid
graph TD
    User["User Natural Language Query"] --> Web["Flask Web Interface"]
    Web --> NLP["SpaCy NLP and Entity Parsing"]
    NLP --> Emb["SentenceTransformer Embeddings"]
    Emb --> KG["Knowledge Graph Search and Vector Matching"]
    KG --> Context["Graph Context and Multi-Hop Entity Aggregation"]
    Context --> LLM["Ollama LLaMA 3.2 Reasoning Engine"]
    LLM --> Recs["Explainable Recommendations and Metadata"]
    Recs --> UI["Interactive Web Dashboard"]
```

---

## 🚀 Key Features

- **🕸️ Graph-Powered Relational Search**: Captures rich multi-hop relationships between movies, directors, cast members, genres, production companies, and themes.
- **⚡ Semantic Search & Embeddings**: Utilizes `all-MiniLM-L6-v2` from `sentence-transformers` for dense vector indexing and cosine similarity retrieval across graph nodes.
- **🧠 Local LLM Reasoning**: Integrates Ollama (`llama3.2`) to synthesize query context, explain reasoning paths, and generate conversational suggestions without cloud API costs.
- **🔍 Entity Recognition (NER)**: Employs `en_core_web_sm` (SpaCy) to detect film titles, people, dates, and sentiment cues from free-form user prompts.
- **🌐 Interactive Web Dashboard**: Flask-based responsive UI with search, real-time status, and graph visualization diagrams.
- **📊 Quantitative Evaluation**: Includes benchmark scripts (`performance_metrics.py`) to measure query latency, recall, and recommendation relevance.

---

## 📁 Repository Structure

```
├── app.py                             # Core Flask application and CAG pipeline
├── embeddings_creator.py              # Embedding generation and graph indexing
├── performance_metrics.py             # Evaluation benchmarks and latency tests
├── movies_metadata_sample.csv         # Curated movie dataset sample
├── movie_knowledge_graph.pkl          # Serialized Knowledge Graph object
├── adv_knowledge_graph_nodes.csv      # Node relations & attributes
├── Flowchart.png                      # System pipeline flowchart
├── Flow Diagram.pptx                  # Architecture presentation
└── templates/
    └── index.html                     # Web UI template
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Python 3.9+
- [Ollama](https://ollama.ai/) installed and running locally

### 2. Pull the LLM Model
```bash
ollama pull llama3.2
```

### 3. Clone and Install Dependencies
```bash
git clone https://github.com/Saiyam008/Knowledge-Graph-Movie-Recommendation-System.git
cd Knowledge-Graph-Movie-Recommendation-System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install flask numpy pandas sentence-transformers spacy ollama tqdm scikit-learn
python -m spacy download en_core_web_sm
```

---

## 🏃 Running the Application

1. **Start the Flask server:**
   ```bash
   python app.py
   ```
2. Open your browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

3. **Run Performance Metrics & Evaluation:**
   ```bash
   python performance_metrics.py
   ```

---

## 💡 Example Queries

- *"Recommend sci-fi thrillers directed by Christopher Nolan with mind-bending plots like Inception."*
- *"Find dark comedy movies featuring Leonardo DiCaprio or Brad Pitt from the late 90s/early 2000s."*
- *"Movies with high visual aesthetics similar to Blade Runner 2049 and Denis Villeneuve's style."*

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
