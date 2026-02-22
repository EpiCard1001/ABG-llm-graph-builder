"""
Fix remaining get_llm() calls with spacing issues.
Run: python fix_remaining_get_llm.py
"""

import re
from pathlib import Path

def fix_file(file_path, patterns):
    """Fix patterns in a specific file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Apply all patterns
        for pattern, replacement in patterns:
            content = re.sub(pattern, replacement, content)
        
        # Write if changed
        if content != original_content:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            return True
        return False
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False

# Patterns for spacing variations (NO space after comma)
patterns = [
    (r'llm,model_name,\s*_\s*=\s*get_llm\(', r'llm = get_llm('),
    (r'llm,\s*model_name,callback_handler\s*=\s*get_llm\(', r'llm = get_llm('),
]

backend_dir = Path(__file__).parent / 'backend' / 'src'

# Files that still need fixing
files_to_fix = [
    'communities.py',
    'diffbot_transformer.py',
]

print("Fixing remaining files...")
print("=" * 60)

fixed_count = 0

for filename in files_to_fix:
    file_path = backend_dir / filename
    
    if not file_path.exists():
        print(f"⊘ Skipped: {filename} (not found)")
        continue
    
    if fix_file(file_path, patterns):
        print(f"✓ Fixed: {filename}")
        fixed_count += 1
    else:
        print(f"○ No changes: {filename}")

print("=" * 60)
print(f"Fixed {fixed_count} files")
print("=" * 60)

# Now fix the return statement in llm.py
print("\nFixing return statement in llm.py...")
print("=" * 60)

llm_file = backend_dir / 'llm.py'

if llm_file.exists():
    try:
        with open(llm_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Fix the return statement
        original = content
        content = re.sub(
            r'return llm,\s*model_name,\s*callback_handler',
            r'return llm',
            content
        )
        
        if content != original:
            with open(llm_file, 'w', encoding='utf-8') as f:
                f.write(content)
            print("✓ Fixed return statement in llm.py")
        else:
            print("○ Return statement already correct in llm.py")
    except Exception as e:
        print(f"✗ Error fixing llm.py: {e}")
else:
    print("✗ llm.py not found")

# Fix llm_2.py if it exists
llm2_file = backend_dir / 'llm_2.py'

if llm2_file.exists():
    try:
        with open(llm2_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original = content
        content = re.sub(
            r'return llm,\s*model_name,\s*callback_handler',
            r'return llm',
            content
        )
        
        if content != original:
            with open(llm2_file, 'w', encoding='utf-8') as f:
                f.write(content)
            print("✓ Fixed return statement in llm_2.py")
        else:
            print("○ Return statement already correct in llm_2.py")
    except Exception as e:
        print(f"✗ Error fixing llm_2.py: {e}")

print("=" * 60)
print("\n✅ All fixes complete! Now run: python test_setup.py")