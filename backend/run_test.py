"""Quick test to verify Gemini and embeddings work."""
import os
from dotenv import load_dotenv
from src.llm import get_llm
from src.shared.common_fn import load_embedding_model

load_dotenv()

# Test 1: Check environment variables
print("=" * 80)
print("ENVIRONMENT VARIABLES CHECK")
print("=" * 80)
print(f"GOOGLE_API_KEY: {'✓ Set' if os.getenv('GOOGLE_API_KEY') else '✗ Missing'}")
print(f"NEO4J_URI: {os.getenv('NEO4J_URI')}")
print(f"LLM_MODEL_CONFIG_GEMINI_3_FLASH_PREVIEW: {os.getenv('LLM_MODEL_CONFIG_GEMINI_3_FLASH_PREVIEW')}")
print(f"EMBEDDING_MODEL: {os.getenv('EMBEDDING_MODEL')}")
print()

# Test 2: Load Gemini model
print("=" * 80)
print("LLM MODEL TEST")
print("=" * 80)
try:
    llm = get_llm("gemini-3-flash-preview")
    print(f"✓ Successfully loaded: {llm.__class__.__name__}")
    
    # Test inference
    response = llm.invoke("What is the capital of France?")
    print(f"✓ Model response: {response.content[:100]}...")
except Exception as e:
    print(f"✗ Error loading LLM: {e}")
print()

# Test 3: Load embedding model
print("=" * 80)
print("EMBEDDING MODEL TEST")
print("=" * 80)
try:
    embeddings, dimension  = load_embedding_model("all-MiniLM-L6-v2")
    print(f"✓ Loaded embeddings: dimension={dimension}")
    
    # Test embedding
    test_embedding = embeddings.embed_query("test")
    print(f"✓ Generated embedding of length: {len(test_embedding)}")
except Exception as e:
    print(f"✗ Error loading embeddings: {e}")
print()

print("=" * 80)
print("SETUP VERIFICATION COMPLETE")
print("=" * 80)