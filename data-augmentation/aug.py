import json
import jsonlines
from google import genai
import time
import random
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# MULTI-KEY GEMINI CONFIG
# -----------------------------
API_KEYS = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 5)]

clients = [genai.Client(api_key=k) for k in API_KEYS]
current_client = 0  # start with first key

# -----------------------------
# FILE PATHS
# -----------------------------
input_file = "dataset-versions\dataset-final.jsonl"
output_file = "data-augmentation\dataset-final-augmented.jsonl"

# -----------------------------
# PARAPHRASING FUNCTION
# -----------------------------
def generate_paraphrases(question, n=2, retries=5):
    """
    Generate n paraphrases using Gemini API.
    Automatically switches API keys if one hits the rate limit.
    Retries gracefully before skipping.
    """
    global current_client
    for attempt in range(retries):
        try:
            prompt = f"Paraphrase the following question {n} times in different ways, keeping the meaning same. Output only the paraphrased questions, one per line, no explanations:\n\n{question}"

            response = clients[current_client].models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt,
            )

            text = response.text.strip()
            lines = [line.strip("-•* ").strip() for line in text.split("\n") if line.strip()]

            clean_lines = [
                l for l in lines 
                if len(l.split()) > 3 and not l.lower().startswith(("here", "paraphrase", "sure"))
            ]

            if clean_lines:
                return clean_lines[:n]
            else:
                print(f"⚠️ Empty or invalid response, retrying...")
        except Exception as e:
            err = str(e)
            if "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                # Rotate to next API key
                old_client = current_client
                current_client = (current_client + 1) % len(clients)
                print(f"🚦 Quota limit hit on key #{old_client+1}, switching to key #{current_client+1}...")
                time.sleep(5)
            else:
                print(f"[Attempt {attempt+1}] Error for '{question[:50]}...': {e}")

        # wait before retrying same or next key
        time.sleep(random.uniform(2, 4))

    print(f"⚠️ Skipped (no valid paraphrases): {question}")
    return []

# -----------------------------
# MAIN PROCESS
# -----------------------------
processed = 0
total = 0

# Count total questions
with jsonlines.open(input_file) as reader:
    total = sum(1 for _ in reader)

# Process questions
with jsonlines.open(input_file) as reader, jsonlines.open(output_file, mode="a") as writer:
    for idx, item in enumerate(reader, start=1):
        original_q = item["question"]
        answer = item["answer"]

        # Write original
        writer.write({"question": original_q, "answer": answer})
        processed += 1
        print(f"[{processed}/{total}] ✅ Original added: {original_q[:60]}")

        # Generate paraphrases
        paraphrases = generate_paraphrases(original_q, n=2)
        for pq in paraphrases:
            writer.write({"question": pq, "answer": answer})
            processed += 1
            print(f"   ↳ Paraphrase added: {pq[:60]}")

        # Random small delay between requests
        time.sleep(random.uniform(0.6, 1.2))

print(f"\n✅ Paraphrasing complete! {processed} total QnA entries written to '{output_file}'.")
