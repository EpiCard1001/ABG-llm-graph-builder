import os
import asyncio
import json
import time
import random
from tqdm import tqdm
from datasets import load_dataset
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Set User Agent to avoid LangChain warnings
os.environ["USER_AGENT"] = "KG-Builder-App/1.0"

# Import your patched machinery
from src.entities.user_credential import Neo4jCredentials
from src.entities.source_extract_params import SourceScanExtractParams
from src.main import extract_graph_from_file_local_file

load_dotenv(override=True)

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
MODEL_NAME = "gemini-3-pro-preview"

TEMP_DIR = os.path.join(os.getcwd(), "temp_stories")
os.makedirs(TEMP_DIR, exist_ok=True)

async def run_kg_pipeline():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    credentials = Neo4jCredentials(
        uri=NEO4J_URI, userName=NEO4J_USER, password=NEO4J_PASSWORD, database=NEO4J_DATABASE
    )

    print("Loading CoQA and attaching original indices...")
    raw_dataset = load_dataset("stanfordnlp/coqa", split="train")
    
    # --- REQUIREMENT: Capture Original Index ---
    # We add a column 'original_idx' before shuffling
    indexed_dataset = raw_dataset.map(lambda _, idx: {'original_idx': idx}, with_indices=True)
    
    # Now shuffle and take 100
    sampled_stories = indexed_dataset.shuffle(seed=42).select(range(100))

    final_dataset = {} # Key: original_idx, Value: adjacency_list
    output_file = "coqa_knowledge_graphs.json"

    for i, item in enumerate(tqdm(sampled_stories, desc="Processing Stories")):
        story_text = item['story']
        original_idx = str(item['original_idx']) # This is the index in the original dataset
        
        # A. Cleanup (Isolation)
        with driver.session(database=NEO4J_DATABASE) as session:
            session.run("MATCH (n) DETACH DELETE n")

        # B. Prepare Temp File for score.py logic
        temp_file_path = os.path.join(TEMP_DIR, f"story_{original_idx}.txt")
        with open(temp_file_path, "w", encoding="utf-8") as f:
            f.write(story_text)

        # C. Extraction Parameters
        # In run_sequential.py, update the params creation
        params = SourceScanExtractParams(
            model=MODEL_NAME,
            source_type="local file",
            file_name=os.path.basename(temp_file_path),
            source_url="",
            wiki_query="",
            retry_condition="",
            # ADD THESE TWO LINES TO PREVENT THE NONETYPE ERROR
            chunk_size=10000, 
            chunk_overlap=200
        )

        try:
            # D. Call the "Heavy Machinery" (extract_graph_from_file_local_file)
            await extract_graph_from_file_local_file(credentials, params, temp_file_path)

            # E. Retrieve Adjacency List
            query = """
            MATCH (s:`__Entity__`)-[r]->(t:`__Entity__`)
            RETURN s.id AS source, type(r) AS relation, t.id AS target
            """
            
            with driver.session(database=NEO4J_DATABASE) as session:
                records = session.run(query)
                
                # Format: { source: [[target, rel], ...] }
                adj_list = {}
                for record in records:
                    src = record['source']
                    if src not in adj_list:
                        adj_list[src] = []
                    adj_list[src].append([record['target'], record['relation']])

            # F. Assign to main dictionary using ORIGINAL index as key
            final_dataset[original_idx] = adj_list

            # G. Incremental save
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(final_dataset, f, indent=4)

        except Exception as e:
            print(f"\n❌ Error on original index {original_idx}: {e}")
            final_dataset[original_idx] = {"error": str(e)}
        
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            time.sleep(2) # Safe rate limit

    driver.close()
    print(f"\n✅ Processing complete. Final results in {output_file}")

if __name__ == "__main__":
    asyncio.run(run_kg_pipeline())