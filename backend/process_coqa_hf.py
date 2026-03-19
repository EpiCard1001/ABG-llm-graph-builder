"""
Standalone script to process CoQA stories from Hugging Face dataset.

Usage:
    python process_coqa_huggingface.py --num_stories 50 --output_file coqa_graphs.json

Requirements:
    pip install datasets langchain-google-genai
"""

import asyncio
import json
import logging
import os
import random
import time
from datetime import datetime
from typing import Dict, List

from datasets import load_dataset
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph

from src.create_chunks import CreateChunksofDocument
from src.entities.source_node import sourceNode
from src.entities.user_credential import Neo4jCredentials
from src.graphDB_dataAccess import graphDBdataAccess
from src.llm import get_graph_from_llm
from src.make_relationships import (
    create_chunk_embeddings,
    create_chunk_vector_index,
    create_relation_between_chunks,
    merge_relationship_between_chunk_and_entites
)
from src.shared.common_fn import (
    create_graph_database_connection,
    get_chunk_and_graphDocument,
    handle_backticks_nodes_relationship_id_type,
    save_graphDocuments_in_neo4j
)

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'coqa_processing_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class CoQAGraphBuilder:
    """Process CoQA stories from Hugging Face into Neo4j knowledge graphs."""
    
    def __init__(
        self,
        neo4j_credentials: Neo4jCredentials,
        model: str = "gemini-3-pro-preview",  # Changed from "gemini_2_0_flash_preview"
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        embedding_provider: str = "sentence_transformer",  # Changed from "openai"
        embedding_model: str = "all-MiniLM-L6-v2"  # Free local model
    ):
        """
        Initialize the graph builder.
        
        Args:
            neo4j_credentials: Neo4j database credentials
            model: LLM model name (e.g., "gemini_2_0_flash_preview")
            chunk_size: Token size for chunks
            chunk_overlap: Overlap between chunks
            embedding_provider: Embedding provider
            embedding_model: Embedding model name
        """
        self.credentials = neo4j_credentials
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        
        # Create graph connection
        self.graph = create_graph_database_connection(neo4j_credentials)
        self.graphDb_data_Access = graphDBdataAccess(self.graph)
        
        logger.info(f"Initialized CoQA Graph Builder with model: {model}")
    
    def clear_database(self):
        """Clear all nodes and relationships from Neo4j."""
        logger.info("Clearing Neo4j database...")
        clear_query = "MATCH (n) DETACH DELETE n"
        self.graph.query(clear_query)
        logger.info("✓ Database cleared")
    
    def load_coqa_dataset(self) -> List[Dict]:
        """Load CoQA dataset from Hugging Face."""
        logger.info("Loading CoQA dataset from Hugging Face...")
        dataset = load_dataset("stanfordnlp/coqa", split="train")
        logger.info(f"✓ Loaded {len(dataset)} stories from CoQA")
        return dataset
    
    def sample_stories(self, dataset, num_stories: int, random_seed: int = 42) -> List[tuple]:
        """
        Randomly sample stories from dataset.
        
        Args:
            dataset: Hugging Face dataset
            num_stories: Number of stories to sample
            random_seed: Random seed for reproducibility
            
        Returns:
            List of (index, story) tuples
        """
        random.seed(random_seed)
        total_stories = len(dataset)
        
        # Sample random indices
        sample_indices = random.sample(range(total_stories), min(num_stories, total_stories))
        sample_indices.sort()  # Sort for consistent processing
        
        sampled_stories = [(idx, dataset[idx]) for idx in sample_indices]
        
        logger.info(f"✓ Sampled {len(sampled_stories)} stories: {sample_indices[:10]}...")
        return sampled_stories
    
    def convert_story_to_document(self, story_index: int, story: Dict) -> Document:
        """
        Convert CoQA story to LangChain Document.
        
        Args:
            story_index: Index in dataset (will be used as story ID)
            story: Story dict from Hugging Face dataset
            
        Returns:
            LangChain Document
        """
        story_text = story['story']
        
        metadata = {
            'story_id': f"coqa_{story_index}",  # Assign ID based on index
            'index': story_index,
            'source': story.get('source', 'unknown'),
            'num_questions': len(story.get('questions', [])),
        }
        
        logger.info(f"Converted story {story_index} to Document ({len(story_text)} chars)")
        
        return Document(page_content=story_text, metadata=metadata)
    
    async def process_single_story(self, story_index: int, story: Dict) -> Dict:
        """
        Process a single story: chunk → extract entities → build graph.
        
        Args:
            story_index: Story index (used as ID)
            story: Story dict from dataset
            
        Returns:
            Processing results
        """
        story_id = f"coqa_{story_index}"
        logger.info(f"\n{'='*80}\nProcessing Story {story_index}\n{'='*80}")
        
        # Convert to Document
        document = self.convert_story_to_document(story_index, story)
        pages = [document]
        
        # Create source node
        obj_source_node = sourceNode()
        obj_source_node.file_name = story_id
        obj_source_node.file_type = 'text'
        obj_source_node.file_source = 'coqa_huggingface'
        obj_source_node.file_size = len(document.page_content)
        obj_source_node.model = self.model
        obj_source_node.created_at = datetime.now()
        obj_source_node.status = "Processing"
        
        self.graphDb_data_Access.create_source_node(obj_source_node)
        logger.info(f"✓ Created source node: {story_id}")
        
        # Create chunks
        logger.info("Creating chunks...")
        create_chunks_obj = CreateChunksofDocument(pages, self.graph)
        chunks = create_chunks_obj.split_file_into_chunks(
            self.chunk_size, 
            self.chunk_overlap, 
            email=""  # No user email needed
        )
        logger.info(f"✓ Created {len(chunks)} chunks")
        
        # Create chunk relationships
        chunkId_chunkDoc_list = create_relation_between_chunks(
            self.graph, story_id, chunks
        )
        logger.info(f"✓ Created chunk relationships")
        
        # Create vector index
        create_chunk_vector_index(
            self.graph
            # self.embedding_provider, 
            # self.embedding_model
        )
        
        # Create embeddings
        create_chunk_embeddings(
            self.graph,
            chunkId_chunkDoc_list,
            story_id
            # self.embedding_provider,
            # self.embedding_model
        )
        logger.info(f"✓ Created chunk embeddings")
        
        # Extract entities using LLM
        logger.info("Extracting entities with LLM...")
        graph_documents, token_usage = await get_graph_from_llm(
            model=self.model,
            chunkId_chunkDoc_list=chunkId_chunkDoc_list,
            allowedNodes="",  # Allow all node types
            allowedRelationship="",  # Allow all relationships
            chunks_to_combine=1,
            additional_instructions=""
        )
        logger.info(f"✓ Extracted entities (used {token_usage} tokens)")
        
        # Clean and save graph documents
        cleaned_graph_documents = handle_backticks_nodes_relationship_id_type(graph_documents)
        save_graphDocuments_in_neo4j(self.graph, cleaned_graph_documents)
        logger.info(f"✓ Saved graph documents to Neo4j")
        
        # Link chunks to entities
        chunks_and_graphDocuments_list = get_chunk_and_graphDocument(
            cleaned_graph_documents, chunkId_chunkDoc_list
        )
        merge_relationship_between_chunk_and_entites(
            self.graph, chunks_and_graphDocuments_list
        )
        logger.info(f"✓ Created chunk-entity relationships")
        
        # Update document status
        obj_source_node.status = "Completed"
        self.graphDb_data_Access.update_source_node(obj_source_node)
        
        # Get counts
        count_response = self.graphDb_data_Access.update_node_relationship_count(story_id)
        node_count = count_response[story_id].get('nodeCount', 0)
        rel_count = count_response[story_id].get('relationshipCount', 0)
        
        logger.info(f"✓ Story {story_index} completed: {node_count} nodes, {rel_count} relationships")
        
        return {
            "story_id": story_id,
            "story_index": story_index,
            "node_count": node_count,
            "relationship_count": rel_count,
            "chunk_count": len(chunks),
            "token_usage": token_usage
        }
    
    # def get_adjacency_list(self, story_id: str) -> Dict:
    #     """
    #     Retrieve graph as adjacency list for a story.
        
    #     Args:
    #         story_id: Story ID (e.g., "coqa_0")
            
    #     Returns:
    #         Adjacency list representation
    #     """
    #     logger.info(f"Retrieving adjacency list for {story_id}...")
        
    #     # Query to get all entities and their relationships
    #     query = """
    #     MATCH (d:Document {fileName: $story_id})
    #     OPTIONAL MATCH (d)<-[:PART_OF]-(c:Chunk)
    #     OPTIONAL MATCH (c)-[:HAS_ENTITY]->(e)
    #     WHERE NOT 'Chunk' IN labels(e) AND NOT 'Document' IN labels(e)
    #     WITH collect(DISTINCT e) as entities
        
    #     UNWIND entities as e1
    #     OPTIONAL MATCH (e1)-[r]->(e2)
    #     WHERE e2 IN entities 
    #         AND NOT type(r) IN ['PART_OF', 'HAS_ENTITY', 'NEXT_CHUNK', 'FIRST_CHUNK']
        
    #     WITH e1, collect({
    #         target: e2.id,
    #         type: type(r),
    #         properties: properties(r)
    #     }) as relationships
        
    #     RETURN {
    #         node_id: e1.id,
    #         node_label: labels(e1)[0],
    #         properties: properties(e1),
    #         neighbors: relationships
    #     } as node_data
    #     """
        
    #     result = self.graph.query(query, params={"story_id": story_id})
        
    #     # Build adjacency list
    #     adjacency_list = {}
        
    #     for record in result:
    #         node_data = record['node_data']
    #         node_id = node_data['node_id']
            
    #         adjacency_list[node_id] = {
    #             "label": node_data['node_label'],
    #             "properties": node_data['properties'],
    #             "neighbors": [
    #                 n for n in node_data['neighbors'] 
    #                 if n['target'] is not None
    #             ]
    #         }
        
    #     num_nodes = len(adjacency_list)
    #     num_edges = sum(len(v['neighbors']) for v in adjacency_list.values())
        
    #     logger.info(f"✓ Retrieved adjacency list: {num_nodes} nodes, {num_edges} edges")
        
    #     return adjacency_list
    def get_adjacency_list(self):
        query = """
        MATCH (s:`__Entity__`)-[r]->(t:`__Entity__`)
        RETURN
            s.id AS source,
            type(r) AS relation,
            t.id AS target
        """

        result = self.graph.query(query)

        adjacency = {}

        for record in result:
            src = record["source"]
            tgt = record["target"]
            rel = record["relation"]

            if src not in adjacency:
                adjacency[src] = []

            adjacency[src].append([tgt, rel])

        num_nodes = len(adjacency)
        logger.info(f"✓ Retrieved adjacency list: {num_nodes} nodes")

        return adjacency
    
    def save_checkpoint(self, data, output_file):
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    async def process_and_save_stories(
        self,
        num_stories: int = 50,
        output_file: str = "coqa_adjacency_lists.json",
        random_seed: int = 42
    ):
        """
        Main pipeline: sample → process → save adjacency lists.
        
        Args:
            num_stories: Number of stories to sample and process
            output_file: Output JSON file path
            random_seed: Random seed for sampling
        """
        # Load dataset
        dataset = self.load_coqa_dataset()
        
        # Sample stories
        sampled_stories = self.sample_stories(dataset, num_stories, random_seed)
        
        # Dictionary to store all adjacency lists
        all_adjacency_lists = {}
        
        # Process each story
        for story_index, story in sampled_stories:
            try:
                # Process story
                self.clear_database()

                result = await self.process_single_story(story_index, story)
                
                # Get adjacency list
                # story_id = result['story_id']
                adjacency_list = self.get_adjacency_list()
                
                # Store with index as key
                all_adjacency_lists[str(story_index)] = adjacency_list
                self.save_checkpoint(all_adjacency_lists, output_file)

                logger.info(f"✓ Saved adjacency list for story {story_index}")
                
                # Clear database for next story
                # self.clear_database()
                
                # Small delay to avoid rate limiting
                await asyncio.sleep(1)
                
            except Exception as e:
                logger.error(f"✗ Error processing story {story_index}: {e}")
                all_adjacency_lists[story_index] = {
                    "error": str(e)
                }
                self.save_checkpoint(all_adjacency_lists, output_file)
        
        # Save all adjacency lists to JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_adjacency_lists, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"✓ COMPLETED: Processed {len(sampled_stories)} stories")
        logger.info(f"✓ Saved adjacency lists to: {output_file}")
        logger.info(f"{'='*80}\n")


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Process CoQA stories into knowledge graphs')
    parser.add_argument('--num_stories', type=int, default=50, 
                       help='Number of stories to sample and process (default: 50)')
    parser.add_argument('--output_file', type=str, default='coqa_adjacency_lists.json',
                       help='Output JSON file (default: coqa_adjacency_lists.json)')
    # parser.add_argument('--model', type=str, default='gemini_2_0_flash_preview',
    #                    help='LLM model (default: gemini_2_0_flash_preview)')
    parser.add_argument('--model', type=str, default='gemini-3-pro-preview',
                   help='LLM model (default: gemini-3-pro-preview)')
    parser.add_argument('--chunk_size', type=int, default=512,
                       help='Chunk size in tokens (default: 512)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for sampling (default: 42)')
    
    args = parser.parse_args()
    
    # Get Neo4j credentials from environment
    credentials = Neo4jCredentials(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        userName=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "password"),
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    )
    
    print("DEBUG CREDENTIALS:")
    print(f"URI: '{credentials.uri}'")
    print(f"Username: '{credentials.userName}'")
# Note: Be careful not to print your password into a public log!
    # Initialize graph builder
    builder = CoQAGraphBuilder(
        neo4j_credentials=credentials,
        model=args.model,
        chunk_size=args.chunk_size
    )
    
    # Process stories and save adjacency lists
    await builder.process_and_save_stories(
        num_stories=args.num_stories,
        output_file=args.output_file,
        random_seed=args.random_seed
    )


if __name__ == "__main__":
    asyncio.run(main())