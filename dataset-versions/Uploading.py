import os
from dotenv import load_dotenv
from datasets import Dataset, DatasetDict
from huggingface_hub import login
import json

# -----------------------
# Load environment from custom folder
# -----------------------
ENV_PATH = ".env"  # <-- your .env location
load_dotenv(dotenv_path=ENV_PATH)
HF_TOKEN = os.getenv("HF_TOKEN")

# -----------------------
# Config
# -----------------------
INPUT_FILE = "dataset-versions\dataset-final.jsonl"
HF_REPO = "Vaibhav7625/crypto_qna_dataset"

# -----------------------
# Load dataset
# -----------------------
data = [json.loads(line) for line in open(INPUT_FILE, "r", encoding="utf-8")]
dataset = Dataset.from_list(data)
dataset_dict = DatasetDict({"train": dataset})

# -----------------------
# Login and push to HF
# -----------------------
login(token=HF_TOKEN)
dataset_dict.push_to_hub(HF_REPO, private=False)

print(f"Dataset successfully uploaded to Hugging Face: {HF_REPO}")
