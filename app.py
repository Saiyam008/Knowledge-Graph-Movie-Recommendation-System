import json
import os
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from flask import Flask, request, jsonify, render_template
import logging
from tqdm import tqdm
import concurrent.futures
import webbrowser
import threading
import time
from functools import lru_cache
import spacy

class KnowledgeGraphCAG:
    def __init__(
        self, 
        json_path='knowledge_graph_for_llm.json', 
        chunk_size=1000, 
        embedding_model='all-MiniLM-L6-v2'
    ):
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Configuration
        self.chunk_size = chunk_size
        self.json_path = json_path

        # Initialize NLP models
        try:
            # Embedding model for semantic search
            self.embedding_model = SentenceTransformer(embedding_model)
            
            # SpaCy for advanced query understanding
            self.nlp = spacy.load('en_core_web_sm')
            
            self.logger.info("NLP models initialized")
        except Exception as e:
            self.logger.error(f"Error initializing NLP models: {e}")
            raise
        
        # Load Knowledge Graph
        try:
            with open(json_path, 'r') as f:
                self.kg_data = json.load(f)
            self.logger.info(f"Total Nodes in Knowledge Graph: {len(self.kg_data.get('nodes', []))}")
        except Exception as e:
            self.logger.error(f"Error loading Knowledge Graph: {e}")
            self.kg_data = {}
        
        # Preprocess and embed knowledge graph
        self.prepare_embeddings_chunked()
        
        # Ollama model configuration
        self.ollama_model = 'llama3.2'
        self.ollama_timeout = 60  # Increased timeout
    
    def prepare_embeddings_chunked(self):
        """
        Process knowledge graph in chunks to handle large graphs
        """
        self.node_texts = []
        self.node_embeddings = []
        
        # Get all nodes
        nodes = self.kg_data.get('nodes', [])
        total_nodes = len(nodes)
        
        # Process in chunks
        for i in range(0, total_nodes, self.chunk_size):
            chunk = nodes[i:i+self.chunk_size]
            
            with concurrent.futures.ThreadPoolExecutor() as executor:
                # Prepare node texts for this chunk
                chunk_texts = list(tqdm(
                    executor.map(self._create_comprehensive_node_text, chunk), 
                    total=len(chunk), 
                    desc=f"Processing Nodes {i} to {i+self.chunk_size}"
                ))
                
                # Generate embeddings for this chunk
                chunk_embeddings = list(tqdm(
                    executor.map(self.embedding_model.encode, chunk_texts), 
                    total=len(chunk_texts), 
                    desc=f"Generating Embeddings for Chunk {i} to {i+self.chunk_size}"
                ))
            
            # Append chunk results
            self.node_texts.extend(chunk_texts)
            self.node_embeddings.append(np.array(chunk_embeddings))
        
        # Combine embeddings
        self.node_embeddings = np.vstack(self.node_embeddings)
        
        self.logger.info(f"Prepared comprehensive embeddings for {len(self.node_texts)} nodes")
    
    def _create_comprehensive_node_text(self, node):
        """
        Create an extremely detailed text representation of a node
        """
        text_parts = []
        
        # Enhanced node text generation
        for key, value in node.items():
            try:
                # More comprehensive text generation
                if value and key not in ['id', 'type']:
                    # Handle different types of values
                    if isinstance(value, (list, dict)):
                        str_value = json.dumps(value)
                    else:
                        str_value = str(value)
                    
                    # Limit length but be more inclusive
                    if len(str_value) < 1000:  # Increased max length
                        text_parts.append(f"{key.replace('_', ' ').title()}: {str_value}")
            except Exception as e:
                self.logger.warning(f"Error processing node attribute: {e}")
                continue
        
        # Add node type for additional context
        text_parts.append(f"Node Type: {node.get('type', 'Unknown')}")
        
        return " | ".join(text_parts)
    
    def analyze_query(self, query):
        """
        Advanced query analysis using SpaCy
        """
        doc = self.nlp(query)
        
        # Extract key components
        entities = [ent.text for ent in doc.ents]
        noun_chunks = [chunk.text for chunk in doc.noun_chunks]
        keywords = [token.lemma_ for token in doc if not token.is_stop and token.pos_ in ['NOUN', 'VERB', 'PROPN']]
        
        return {
            'entities': entities,
            'noun_chunks': noun_chunks,
            'keywords': keywords
        }
    
    def retrieve_comprehensive_context(self, query, top_k=50):
        """
        Enhanced context retrieval with multi-dimensional search
        """
        # Analyze query
        query_analysis = self.analyze_query(query)
        
        # Combine all search terms
        search_terms = (
            query_analysis['entities'] + 
            query_analysis['noun_chunks'] + 
            query_analysis['keywords'] + 
            [query]
        )
        
        # Aggregate context from multiple search terms
        comprehensive_context = []
        
        for term in search_terms:
            # Generate embedding for the search term
            term_embedding = self.embedding_model.encode(term)
            
            # Calculate cosine similarities
            similarities = np.dot(self.node_embeddings, term_embedding) / (
                np.linalg.norm(self.node_embeddings, axis=1) * 
                np.linalg.norm(term_embedding)
            )
            
            # Get top similar nodes for each term
            top_indices = similarities.argsort()[-top_k//len(search_terms):][::-1]
            
            # Add to comprehensive context
            comprehensive_context.extend([
                f"[Relevance to '{term}': {similarities[idx]:.2f}] {self.node_texts[idx]}" 
                for idx in top_indices
            ])
        
        # Remove duplicates and limit total context
        unique_context = list(dict.fromkeys(comprehensive_context))[:top_k]
        
        return "\n".join(unique_context)
    
    @lru_cache(maxsize=100)
    def _cached_ollama_query(self, system_prompt, user_prompt):
        """
        Cached Ollama query with enhanced parameters
        """
        try:
            start_time = time.time()
            
            response = ollama.chat(
                model=self.ollama_model,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                options={
                    'timeout': self.ollama_timeout,
                    'temperature': 0.7,
                    'num_ctx': 4096,  # Increased context window
                    'top_k': 50,
                    'top_p': 0.9
                }
            )
            
            response_time = time.time() - start_time
            self.logger.info(f"Ollama response time: {response_time:.2f} seconds")
            
            return response['message']['content']
        
        except Exception as e:
            self.logger.error(f"Ollama query error: {e}")
            return f"An error occurred while processing the query: {str(e)}"
    
    def query_with_cag(self, query):
        """
        Enhanced Context-Augmented Generation query
        """
        try:
            # Retrieve comprehensive context
            context = self.retrieve_comprehensive_context(query)
            
            # Detailed system prompt
            system_prompt = (
                "You are an advanced AI assistant using a comprehensive knowledge graph. "
                "Your goal is to provide extremely accurate, detailed, and contextually rich information. "
                "Analyze the context meticulously, cross-reference multiple nodes, "
                "and provide a nuanced, scholarly response. If information seems contradictory or incomplete, explain the limitations. "
                "Prioritize factual accuracy and provide clear citations for your information."
            )
            
            # Enhanced full prompt with more context and instructions
            full_prompt = f"""
            Comprehensive Knowledge Graph Context:
            {context}
            
            Detailed Query: {query}
            
            Comprehensive Response Guidelines:
            1. Analyze the context with extreme precision
            2. Cross-reference multiple context nodes
            3. Provide a multi-dimensional, scholarly response
            4. Explicitly state the source and reliability of information
            5. If context is insufficient, clearly outline what additional research would help
            6. Maintain academic rigor and avoid speculation
            """
            
            # Generate response using enhanced context
            response = self._cached_ollama_query(system_prompt, full_prompt)
            
            return {
                'response': response,
                'context': context  # Kept for potential future use
            }
        
        except Exception as e:
            self.logger.error(f"Error in query_with_cag: {e}")
            return {
                'response': f"An error occurred: {str(e)}",
                'context': ''
            }

# Rest of the code remains the same as in the previous implementation

# Flask Application
app = Flask(__name__)

# Initialize CAG system
cag_system = KnowledgeGraphCAG()

@app.route('/')
def index():
    """
    Render the main interface
    """
    return render_template('index.html')

@app.route('/query', methods=['POST'])
def query_endpoint():
    """
    Flask endpoint for CAG queries
    """
    try:
        # Get query from request
        data = request.json
        query = data.get('query', '')
        
        # Validate query
        if not query:
            return jsonify({
                "error": "No query provided",
                "status": "error"
            }), 400
        
        # Perform CAG query
        result = cag_system.query_with_cag(query)
        
        return jsonify({
            "response": result['response'],
            "status": "success"
        })
    
    except Exception as e:
        app.logger.error(f"Error processing query: {e}")
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500

@app.route('/explore', methods=['GET'])
def explore_knowledge_graph():
    """
    Endpoint to explore the knowledge graph
    """
    try:
        # Get query parameters
        node_type = request.args.get('type', None)
        
        # Filter nodes if type is specified
        if node_type:
            filtered_nodes = [
                node for node in cag_system.kg_data.get('nodes', []) 
                if node.get('type') == node_type
            ]
        else:
            filtered_nodes = cag_system.kg_data.get('nodes', [])
        
        return jsonify({
            "nodes": filtered_nodes,
            "total_nodes": len(filtered_nodes),
            "status": "success"
        })
    
    except Exception as e:
        app.logger.error(f"Error exploring knowledge graph: {e}")
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500

@app.route('/explore', methods=['GET'])
def explore_knowledge_graph():
    """
    Endpoint to explore the knowledge graph
    """
    try:
        # Get query parameters
        node_type = request.args.get('type', None)
        
        # Filter nodes if type is specified
        if node_type:
            filtered_nodes = [
                node for node in cag_system.kg_data.get('nodes', []) 
                if node.get('type') == node_type
            ]
        else:
            filtered_nodes = cag_system.kg_data.get('nodes', [])
        
        return jsonify({
            "nodes": filtered_nodes,
            "total_nodes": len(filtered_nodes),
            "status": "success"
        })
    
    except Exception as e:
        app.logger.error(f"Error exploring knowledge graph: {e}")
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500

def create_html_template():
    """
    Create modern, sleek HTML template for the application
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>KnowledgeGraph AI</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/axios/dist/axios.min.js"></script>
        <style>
            body {
                background-color: #f4f6f9;
                font-family: 'Arial', sans-serif;
            }
            .container {
                max-width: 800px;
                margin: 0 auto;
                padding: 2rem;
            }
            .card {
                border: none;
                box-shadow: 0 10px 25px rgba(0,0,0,0.1);
                border-radius: 15px;
            }
            #response {
                min-height: 300px;
                background-color: #ffffff;
                border-radius: 10px;
                padding: 20px;
                white-space: pre-wrap;
                line-height: 1.6;
            }
            .query-input {
                border-radius: 50px;
                padding: 15px 25px;
                font-size: 16px;
            }
            .submit-btn {
                border-radius: 50px;
                padding: 12px 25px;
                background-color: #4a90e2;
                color: white;
                transition: all 0.3s ease;
            }
            .submit-btn:hover {
                background-color: #357abd;
                transform: translateY(-2px);
            }
            #loading {
                display: none;
                text-align: center;
                margin-top: 20px;
            }
            .spinner {
                width: 50px;
                height: 50px;
                border: 5px solid #f3f3f3;
                border-top: 5px solid #4a90e2;
                border-radius: 50%;
                animation: spin 1s linear infinite;
                margin: 0 auto;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container mt-5">
            <div class="card">
                <div class="card-body p-5">
                    <h1 class="text-center mb-4" style="color: #4a90e2;">
                        🧠 KnowledgeGraph AI
                    </h1>
                    <div class="input-group mb-4">
                        <input 
                            type="text" 
                            id="queryInput" 
                            class="form-control query-input" 
                            placeholder="Ask me anything about movies..."
                            aria-label="Movie Query"
                        >
                        <button 
                            class="btn submit-btn" 
                            type="button" 
                            onclick="submitQuery()"
                        >
                            Generate
                        </button>
                    </div>
                    
                    <div id="loading">
                        <div class="spinner"></div>
                        <p class="text-center mt-2">Generating response...</p>
                    </div>
                    
                    <div 
                        id="response" 
                        class="mt-4 p-3" 
                        style="border: 1px solid #e0e0e0;"
                    >
                        Your AI-powered movie knowledge awaits...
                    </div>
                </div>
            </div>
        </div>

        <script>
            function submitQuery() {
                const queryInput = document.getElementById('queryInput');
                const responseDiv = document.getElementById('response');
                const loadingDiv = document.getElementById('loading');
                
                // Validate input
                if (!queryInput.value.trim()) {
                    responseDiv.innerHTML = 'Please enter a query.';
                    return;
                }

                // Show loading
                responseDiv.innerHTML = '';
                loadingDiv.style.display = 'block';

                axios.post('/query', { query: queryInput.value })
                    .then(response => {
                        loadingDiv.style.display = 'none';
                        responseDiv.innerHTML = response.data.response;
                    })
                    .catch(error => {
                        loadingDiv.style.display = 'none';
                        responseDiv.innerHTML = 
                            "Error: " + 
                            (error.response ? error.response.data.error : error.message);
                    });
            }

            // Allow Enter key to submit
            document.getElementById('queryInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    submitQuery();
                }
            });
        </script>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """
    
    # Ensure templates directory exists
    os.makedirs('templates', exist_ok=True)
    
    # Write HTML file
    with open('templates/index.html', 'w') as f:
        f.write(html_content)

# Function to open browser
def open_browser():
    webbrowser.open('http://127.0.0.1:5000/')

# Main execution
if __name__ == '__main__':
    # Create HTML template
    create_html_template()
    
    # Start browser in a separate thread
    threading.Timer(1.5, open_browser).start()
    
    # Run the Flask app
    app.run(debug=True, use_reloader=False)