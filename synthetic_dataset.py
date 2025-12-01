from rich import print
import os
from openai import OpenAI
from datasets import Dataset, DatasetDict
import json
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time

load_dotenv()

# -----------------------
# Config
# -----------------------
api_keys = [os.getenv(f"NVIDIA_API_KEY_{i}") for i in range(1, 11)]
subtopics_files = [f"subtopics-distributed/subtopics_account_{i}.json" for i in range(1, 11)]

n_questions = 150
question_batch_size = 25
response_batch_size = 15
scoring_batch_size = 25
max_question_tokens = 1024
max_response_tokens = 2048
threshold = 1.5
max_retries = 3

QUESTION_PROMPT_TEMPLATE = """\
Given a topic, generate exactly {n_questions} questions that could be asked about that topic.
Return only the questions, one per line, without any numbering, bullets, or extra text.

Topic: {sub_topic}
"""

RESPONSE_PROMPT_BATCH_TEMPLATE = """\
Given a list of questions, generate 2 responses for each question in the following format:

QUESTION: <question text>
RESPONSE A: <Response A text>
RESPONSE B: <Response B text>

Questions:
{questions}
"""

# -----------------------
# Helpers
# -----------------------
def get_client(api_key):
    return OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key
    )

def generate_questions(client, sub_topic, n_questions, batch_size=50):
    all_questions = []
    start = 0
    retries = 0
    while start < n_questions:
        batch_count = min(batch_size, n_questions - start)
        prompt = QUESTION_PROMPT_TEMPLATE.format(sub_topic=sub_topic, n_questions=batch_count)
        try:
            response = client.chat.completions.create(
                model="meta/llama-3.1-405b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                top_p=0.7,
                max_tokens=max_question_tokens,
            )
            # Clean lines and remove numbering/bullets
            questions = [
                q.strip().lstrip("0123456789.-* ") 
                for q in response.choices[0].message.content.split("\n") 
                if q.strip()
            ]
            if not questions:
                retries += 1
                if retries >= max_retries:
                    print(f"[yellow]Failed to generate batch for {sub_topic}, skipping.[/yellow]")
                    start += batch_count
                    retries = 0
                continue
            all_questions.extend(questions)
            start += batch_count
            retries = 0
        except Exception as e:
            print(f"[red]Failed to generate questions for '{sub_topic}': {e}[/red]")
            retries += 1
            if retries >= max_retries:
                start += batch_count
                retries = 0
            continue
    return all_questions[:n_questions]

def generate_responses_batch(client, questions):
    questions_text = "\n".join(questions)
    prompt = RESPONSE_PROMPT_BATCH_TEMPLATE.format(questions=questions_text)
    try:
        response = client.chat.completions.create(
            model="meta/llama-3.1-405b-instruct",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            top_p=0.7,
            max_tokens=max_response_tokens,
        )
        output = response.choices[0].message.content.split("QUESTION:")
        pairs = []
        for block in output:
            block = block.strip()
            if not block:
                continue
            try:
                q_text = block.split("RESPONSE A:")[0].strip()
                r_a = block.split("RESPONSE A:")[1].split("RESPONSE B:")[0].strip()
                r_b = block.split("RESPONSE B:")[1].strip()
                pairs.append({
                    "question": q_text,
                    "responses": {
                        "response_a": {"response": r_a},
                        "response_b": {"response": r_b}
                    }
                })
            except:
                continue
        return pairs
    except Exception as e:
        print(f"[red]Failed to generate responses batch: {e}[/red]")
        return []

# -----------------------
# Process per account
# -----------------------
def process_account(account_id, api_key, subtopics):
    client = get_client(api_key)
    all_qrp = []

    for sub in subtopics:
        questions = generate_questions(client, sub, n_questions, question_batch_size)
        for i in range(0, len(questions), response_batch_size):
            batch = questions[i:i+response_batch_size]
            pairs = generate_responses_batch(client, batch)
            if pairs:
                # Write entire batch in one go
                with open(f'synthetic-data-raw-generation/synthetic_data_account_{account_id}.jsonl', 'a') as f:
                    f.write("\n".join(json.dumps(item) for item in pairs) + "\n")
            all_qrp.extend(pairs)
    return all_qrp

# -----------------------
# Run all accounts in parallel
# -----------------------
all_results = []
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = []
    for i, (api_key, sub_file) in enumerate(zip(api_keys, subtopics_files), start=1):
        with open(sub_file, "r") as f:
            subtopics = json.load(f)
        futures.append(executor.submit(process_account, i, api_key, subtopics))
    for f in futures:
        all_results.extend(f.result())

# Merge all accounts
with open("synthetic-data-raw-generation/synthetic_data_all.jsonl", "w") as f:
    f.write("\n".join(json.dumps(item) for item in all_results))