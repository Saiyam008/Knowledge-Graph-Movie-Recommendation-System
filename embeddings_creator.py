import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import logging
import concurrent.futures

class EmbeddingGenerator:
    def __init__(
        self, 
        json_path='knowledge_graph_for_llm.json', 
        output_dir='embeddings',
        embedding_model='all-MiniLM-L6-v2',
        chunk_size=1000
    ):
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Configuration
        self.json_path = json_path
        self.output_dir = output_dir
        self.chunk_size = chunk_size

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Initialize embedding model
        try:
            self.embedding_model = SentenceTransformer(embedding_model)
            self.logger.info(f"Initialized embedding model: {embedding_model}")
        except Exception as e:
            self.logger.error(f"Embedding model initialization error: {e}")
            raise

    def _create_comprehensive_node_text(self, node):
        """
        Create a comprehensive text representation of a node with its edges
        """
        text_parts = []
        
        # Process node attributes
        for key, value in node.items():
            try:
                if value and key not in ['id', 'type']:
                    # Handle different types of values
                    if isinstance(value, (list, dict)):
                        str_value = json.dumps(value)
                    else:
                        str_value = str(value)
                    
                    # Limit length but be more inclusive
                    if len(str_value) < 10000:
                        text_parts.append(f"{key.replace('_', ' ').title()}: {str_value}")
            except Exception as e:
                logging.warning(f"Error processing node attribute: {e}")
                continue
        
        # Add node type for additional context
        text_parts.append(f"Node Type: {node.get('type', 'Unknown')}")
        
        return " | ".join(text_parts)

    def generate_embeddings(self):
        """
        Generate and save embeddings for the entire knowledge graph
        """
        # Load Knowledge Graph
        try:
            with open(self.json_path, 'r') as f:
                kg_data = json.load(f)
            
            nodes = kg_data.get('nodes', [])
            total_nodes = len(nodes)
            
            self.logger.info(f"Total Nodes: {total_nodes}")
        except Exception as e:
            self.logger.error(f"Error loading Knowledge Graph: {e}")
            return

        # Prepare for storing results
        all_node_texts = []
        all_node_embeddings = []
        all_node_metadata = []

        # Process in chunks with tqdm
        for i in tqdm(range(0, total_nodes, self.chunk_size), desc="Processing Knowledge Graph Chunks"):
            chunk = nodes[i:i+self.chunk_size]
            
            # Prepare node texts for this chunk
            with concurrent.futures.ThreadPoolExecutor() as executor:
                chunk_texts = list(tqdm(
                    executor.map(self._create_comprehensive_node_text, chunk),
                    total=len(chunk),
                    desc=f"Creating Node Texts (Chunk {i//self.chunk_size + 1})"
                ))
                
                # Generate embeddings for this chunk
                chunk_embeddings = list(tqdm(
                    executor.map(self.embedding_model.encode, chunk_texts),
                    total=len(chunk_texts),
                    desc=f"Generating Embeddings (Chunk {i//self.chunk_size + 1})"
                ))
            
            # Append chunk results
            all_node_texts.extend(chunk_texts)
            all_node_embeddings.extend(chunk_embeddings)
            
            # Store node metadata
            chunk_metadata = [
                {
                    'id': node.get('id'),
                    'type': node.get('type'),
                    'original_node': node
                } for node in chunk
            ]
            all_node_metadata.extend(chunk_metadata)

        # Convert to numpy array
        node_embeddings = np.array(all_node_embeddings)
        
        # Save embeddings
        np.save(os.path.join(self.output_dir, 'node_embeddings.npy'), node_embeddings)
        
        # Save corresponding node texts and metadata
        with open(os.path.join(self.output_dir, 'node_texts.json'), 'w') as f:
            json.dump(all_node_texts, f)
        
        with open(os.path.join(self.output_dir, 'node_metadata.json'), 'w') as f:
            json.dump(all_node_metadata, f)
        
        self.logger.info(f"Saved embeddings for {len(all_node_texts)} nodes")
        self.logger.info(f"Embedding shape: {node_embeddings.shape}")

def main():
    generator = EmbeddingGenerator(
        json_path='knowledge_graph_for_llm.json',
        output_dir='embeddings',
        chunk_size=1000,
        embedding_model='all-MiniLM-L6-v2'
    )
    generator.generate_embeddings()

if __name__ == '__main__':
    main()