import json
import re

def extract_and_clean_qa(input_file, extracted_file, cleaned_file):
    """
    Extract embedded Q&A pairs from response_b and create cleaned version
    
    Args:
        input_file: Path to input JSONL file
        extracted_file: Path to save extracted Q&A pairs
        cleaned_file: Path to save cleaned original data
    """
    
    extracted_qa = []
    cleaned_data = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Get the original response_b
                original_response_b = data['responses']['response_b']['response']
                cleaned_response_b = original_response_b
                
                # Pattern 1: Find complete Q&A pairs (Question + RESPONSE A: + Answer)
                # These will be extracted to File 1
                complete_qa_pattern = r'\n\n\*\*\d+\.\s*([^*]+)\*\*\n\nRESPONSE A:\s*([^\n]+(?:\n(?!\n\*\*\d+\.)[^\n]*)*)'
                
                matches = re.findall(complete_qa_pattern, original_response_b)
                found_qa = []
                
                if matches:
                    for question, answer in matches:
                        question = question.strip()
                        answer = answer.strip()
                        if answer:  # Only include if there's an actual answer
                            found_qa.append({
                                "question": question,
                                "answer": answer
                            })
                    
                    # Remove complete Q&A pairs from cleaned version
                    cleaned_response_b = re.sub(complete_qa_pattern, '', cleaned_response_b)
                
                # Pattern 2: Find standalone questions (Q-only, no RESPONSE A:)
                # These will only be removed, not extracted
                standalone_q_pattern = r'\n\n\*\*\d+\.\s*[^*]+\*\*(?!\n\nRESPONSE)'
                
                # Remove standalone questions from cleaned version
                cleaned_response_b = re.sub(standalone_q_pattern, '', cleaned_response_b)
                
                # Clean up extra whitespace and newlines
                cleaned_response_b = re.sub(r'\n{3,}', '\n\n', cleaned_response_b).strip()
                
                # Add extracted Q&A pairs to our collection
                extracted_qa.extend(found_qa)
                
                # Create cleaned version of the data
                cleaned_data_item = data.copy()
                cleaned_data_item['responses']['response_b']['response'] = cleaned_response_b
                cleaned_data.append(cleaned_data_item)
                
                if found_qa:
                    print(f"Line {line_num}: Extracted {len(found_qa)} complete Q&A pair(s)")
                
                # Check if we removed any standalone questions
                standalone_matches = re.findall(r'\*\*\d+\.\s*([^*]+)\*\*', original_response_b)
                complete_matches = re.findall(r'\*\*\d+\.\s*([^*]+)\*\*\n\nRESPONSE A:', original_response_b)
                
                if len(standalone_matches) > len(complete_matches):
                    standalone_only = len(standalone_matches) - len(complete_matches)
                    print(f"Line {line_num}: Removed {standalone_only} standalone question(s)")
                
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
    
    # Save extracted Q&A pairs
    with open(extracted_file, 'w', encoding='utf-8') as f:
        for qa in extracted_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + '\n')
    
    # Save cleaned original data
    with open(cleaned_file, 'w', encoding='utf-8') as f:
        for item in cleaned_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"\nSummary:")
    print(f"Total extracted Q&A pairs: {len(extracted_qa)}")
    print(f"Cleaned data saved to: {cleaned_file}")
    print(f"Extracted Q&A pairs saved to: {extracted_file}")

# Usage example
if __name__ == "__main__":
    # Replace with your actual file paths
    input_file = "dataset-versions\synthetic_data_all - Edited.jsonl"  # Your original file
    extracted_file = "dataset-versions\pre-processing\extracted_qa_pairs.jsonl"  # File 1: Extracted Q&A pairs
    cleaned_file = "dataset-versions\pre-processing\cleaned_synthetic_data.jsonl"  # File 2: Cleaned original data
    
    extract_and_clean_qa(input_file, extracted_file, cleaned_file)