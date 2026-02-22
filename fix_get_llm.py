"""
Automatically fix all get_llm() calls in the codebase.
Run: python fix_get_llm.py
"""

import os
import re
from pathlib import Path

# Patterns to replace
patterns = [
    (r'llm, model_name, callback_handler = get_llm\(', r'llm = get_llm('),
    (r'llm, model_name, _ = get_llm\(', r'llm = get_llm('),
    (r'llm, _, _ = get_llm\(', r'llm = get_llm('),
    (r'cypher_llm,model_name, _ = get_llm\(', r'cypher_llm = get_llm('),
    (r'cym,model_name, _ =pher_llm, model_name, _ = get_llm\(', r'cypher_llm = get_llm('),
    (r'qa_ll get_llm\(', r'qa_llm = get_llm('),
    (r'qa_llm, model_name, _ = get_llm\(', r'qa_llm = get_llm('),
]

# Find all Python files in src/
backend_dir = Path(__file__).parent / 'backend' / 'src'
py_files = list(backend_dir.rglob('*.py'))

print(f"Found {len(py_files)} Python files in backend/src/")

changes_made = 0

for py_file in py_files:
    try:
        with open(py_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Apply all patterns
        for pattern, replacement in patterns:
            content = re.sub(pattern, replacement, content)
        
        # Only write if changes were made
        if content != original_content:
            with open(py_file, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✓ Fixed: {py_file.relative_to(backend_dir.parent)}")
            changes_made += 1
    
    except Exception as e:
        print(f"✗ Error processing {py_file}: {e}")

print(f"\n{'='*60}")
print(f"Fixed {changes_made} files")
print(f"{'='*60}")