from openai import OpenAI
import json
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"])

topic = "Cryptocurrency"
n_subtopics = 50  # generate more so you can split later

# 1️⃣ Generate subtopics
resp = client.chat.completions.create(
    model="meta/llama-3.1-70b-instruct",
    messages=[{"role": "system", "content": f"Generate {n_subtopics} unique, diverse subtopics for {topic}."}],
    temperature=0.3
)

subtopics = [s.strip() for s in resp.choices[0].message.content.split("\n") if s.strip()]
print(f"Generated {len(subtopics)} subtopics")

# Save subtopics locally
with open("subtopics.json", "w") as f:
    json.dump(subtopics, f, indent=2)
