import json
from collections import defaultdict, Counter
import difflib

def normalize_question(question):
    """
    Normalize question text for comparison by removing extra whitespace,
    converting to lowercase, and removing common punctuation differences
    """
    # Remove extra whitespace and convert to lowercase
    normalized = ' '.join(question.lower().split())
    # Remove trailing question marks, periods, and asterisks
    normalized = normalized.rstrip('?.*')
    return normalized

def check_duplicates_in_jsonl(file_path, similarity_threshold=0.9):
    """
    Check for duplicate questions in a JSONL file
    
    Args:
        file_path: Path to the JSONL file
        similarity_threshold: Threshold for considering questions as similar (0.0 to 1.0)
    
    Returns:
        dict: Information about duplicates found
    """
    
    print(f"Checking duplicates in: {file_path}")
    print("=" * 50)
    
    questions = []
    question_to_lines = defaultdict(list)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Handle different file structures
                if 'question' in data:
                    # Extracted Q&A pairs file
                    question = data['question']
                elif 'responses' in data:
                    # Original dataset file
                    question = data['question']
                else:
                    continue
                
                normalized_q = normalize_question(question)
                questions.append((line_num, question, normalized_q))
                question_to_lines[normalized_q].append(line_num)
                
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
    
    # Find exact duplicates
    exact_duplicates = {q: lines for q, lines in question_to_lines.items() if len(lines) > 1}
    
    # Find similar questions (fuzzy matching)
    similar_groups = []
    processed_questions = set()
    
    for i, (line_num1, q1, norm_q1) in enumerate(questions):
        if norm_q1 in processed_questions:
            continue
            
        similar_questions = [(line_num1, q1)]
        
        for j, (line_num2, q2, norm_q2) in enumerate(questions[i+1:], i+1):
            if norm_q2 in processed_questions:
                continue
                
            # Calculate similarity
            similarity = difflib.SequenceMatcher(None, norm_q1, norm_q2).ratio()
            if similarity >= similarity_threshold:
                similar_questions.append((line_num2, q2))
                processed_questions.add(norm_q2)
        
        if len(similar_questions) > 1:
            similar_groups.append(similar_questions)
        
        processed_questions.add(norm_q1)
    
    # Print results
    total_questions = len(questions)
    total_exact_duplicates = sum(len(lines) - 1 for lines in exact_duplicates.values())
    
    print(f"Total questions: {total_questions}")
    print(f"Unique normalized questions: {len(set(q[2] for q in questions))}")
    print(f"Exact duplicate questions: {total_exact_duplicates}")
    
    if exact_duplicates:
        print(f"\nEXACT DUPLICATES FOUND:")
        for question, line_numbers in exact_duplicates.items():
            print(f"  Question: '{question}'")
            print(f"  Found on lines: {line_numbers}")
            print()
    
    if similar_groups:
        print(f"SIMILAR QUESTIONS FOUND (threshold: {similarity_threshold}):")
        for group in similar_groups:
            print(f"  Similar group:")
            for line_num, question in group:
                print(f"    Line {line_num}: '{question}'")
            print()
    
    return {
        'total_questions': total_questions,
        'exact_duplicates': exact_duplicates,
        'similar_groups': similar_groups,
        'total_exact_duplicates': total_exact_duplicates
    }

def remove_duplicates_from_jsonl(input_file, output_file, keep_first=True):
    """
    Remove duplicate questions from JSONL file
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file (deduplicated)
        keep_first: If True, keep first occurrence; if False, keep last occurrence
    """
    
    print(f"Removing duplicates from: {input_file}")
    print(f"Output file: {output_file}")
    print("=" * 50)
    
    seen_questions = set()
    kept_lines = []
    duplicate_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    if not keep_first:
        lines = lines[::-1]  # Reverse to process from end if keeping last
    
    for line_num, line in enumerate(lines, 1):
        try:
            data = json.loads(line.strip())
            
            # Handle different file structures
            if 'question' in data:
                question = data['question']
            else:
                # Keep non-question lines as is
                kept_lines.append(line.strip())
                continue
            
            normalized_q = normalize_question(question)
            
            if normalized_q not in seen_questions:
                seen_questions.add(normalized_q)
                kept_lines.append(line.strip())
            else:
                duplicate_count += 1
                print(f"Removed duplicate on line {line_num}: '{question[:60]}...'")
                
        except json.JSONDecodeError as e:
            print(f"Error parsing line {line_num}: {e}")
            # Keep malformed lines to avoid data loss
            kept_lines.append(line.strip())
            continue
    
    if not keep_first:
        kept_lines = kept_lines[::-1]  # Reverse back to original order
    
    # Write deduplicated data
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in kept_lines:
            f.write(line + '\n')
    
    print(f"\nSummary:")
    print(f"Original lines: {len(lines)}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Final lines: {len(kept_lines)}")
    print(f"Deduplicated file saved to: {output_file}")

# Usage example
if __name__ == "__main__":
    
    # File paths - update these to match your files
    files_to_check = [
        "dataset-versions\pre-processing\extracted_qa_pairs.jsonl",      # File 1: Extracted Q&A pairs
        "dataset-versions\pre-processing\cleaned_synthetic_data.jsonl"   # File 2: Cleaned original data
    ]
    
    print("STEP 1: CHECKING FOR DUPLICATES")
    print("="*60)
    
    # Check duplicates in both files
    for file_path in files_to_check:
        try:
            check_info = check_duplicates_in_jsonl(file_path, similarity_threshold=0.9)
            print("\n" + "="*60 + "\n")
        except FileNotFoundError:
            print(f"File not found: {file_path}")
            print("\n" + "="*60 + "\n")
    
    print("\nSTEP 2: REMOVE DUPLICATES")
    print("="*60)
    
    # Ask user if they want to remove duplicates
    response = input("Do you want to remove duplicates? (y/n): ").lower().strip()
    
    if response == 'y':
        for file_path in files_to_check:
            try:
                output_file = file_path.replace('.jsonl', '_deduplicated.jsonl')
                output_file = output_file.replace('pre-processing', 'duplicates-removal')
                remove_duplicates_from_jsonl(file_path, output_file, keep_first=True)
                print("\n" + "="*60 + "\n")
            except FileNotFoundError:
                print(f"File not found: {file_path}")
                print("\n" + "="*60 + "\n")
    else:
        print("Duplicate removal skipped.")