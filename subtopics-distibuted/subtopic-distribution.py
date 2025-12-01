import json
from math import ceil

# Load saved subtopics
with open("subtopics.json") as f:
    subtopics = json.load(f)

n_accounts = 10  # how many free NVIDIA accounts you have
chunks = [subtopics[i::n_accounts] for i in range(n_accounts)]  # round-robin split

# Save each chunk
for idx, chunk in enumerate(chunks):
    with open(f"subtopics-distibuted/subtopics_account_{idx+1}.json", "w") as f:
        json.dump(chunk, f, indent=2)
    print(f"Account {idx+1} -> {len(chunk)} subtopics")