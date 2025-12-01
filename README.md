# Synthetic Cryptocurrency QA Dataset Pipeline

This repository contains a full pipeline for generating a high‑quality QA dataset for cryptocurrency chatbots using multi‑stage LLM generation, scoring, preprocessing, and augmentation.

---

## Project Overview

The dataset is created using the following steps:

1. **Subtopic Distribution**  
   Each of the 10 NVIDIA API keys is assigned a JSON file of distributed cryptocurrency subtopics.

2. **Question Generation**  
   For each subtopic, the script generates:
   - 150 questions  
   - Model: `meta/llama-3.1-405b-instruct`  
   - Batch size: 25  
   - Max tokens: 1024  

3. **Response Generation**  
   For every question, the pipeline generates **two responses**:
   - Batch size: 15  
   - Max tokens: 2048  
   - Output saved per account as `.jsonl`

4. **Merge Raw Dataset**  
   All account files are merged into:
   ```
   synthetic-data-raw-generation/synthetic_data_all.jsonl
   ```

5. **Dataset Cleaning & Preprocessing**  
   Scripts included:
   ```
   pre-processing/pre-processing.py
   duplicates-removal/duplicate-checkremove.py
   ```
   These handle:
   - Removing invalid JSON
   - Deduplication
   - Dropping missing pairs
   - JSON normalization

6. **Scoring & Filtering**  
   A reward model (`Skywork-Reward-V2-Qwen3-0.6B`) scores each response.  
   Responses below the threshold (default **1.5**) are removed.

   Output:
   ```
   scoring-filtering/best_responses_filtered.jsonl
   ```

7. **Data Augmentation (Paraphrasing)**  
   Using Gemini API keys (`GEMINI_API_KEY_1 ... GEMINI_API_KEY_4`), each question is expanded with two paraphrases.

   Output:
   ```
   data-augmentation/dataset-final-augmented.json
   ```

---

## Environment Variables

Your `.env` must contain:

```
NVIDIA_API_KEY=...

NVIDIA_API_KEY_1=...
NVIDIA_API_KEY_2=...
...
NVIDIA_API_KEY_10=...

GEMINI_API_KEY_1=...
GEMINI_API_KEY_2=...
GEMINI_API_KEY_3=...
GEMINI_API_KEY_4=...

HF_TOKEN=...
```

---

## Running the Pipeline

### Generate synthetic dataset

```
python synthetic_dataset.py
```

### Run preprocessing

```
python dataset-versions/pre-processing/pre-processing.py
python dataset-versions/duplicates-removal/duplicate-checkremove.py
```

### Run scoring

```
python dataset-versions/scoring-filtering/scoring.py
```

### Run augmentation

```
python data-augmentation/aug.py
```

---

## File Structure

```
DATASET_CREATION/
│
├── synthetic_dataset.py
├── synthetic-data-raw-generation/
├── dataset-versions/
│   ├── pre-processing/
│   ├── duplicates-removal/
│   ├── scoring-filtering/
│
├── data-augmentation/
├── subtopics-distributed/
└── requirements.txt
```

---

## Final Non-Augmented Dataset

The final cleaned and filtered (non-augmented) dataset used in this project is publicly available on Hugging Face:
**[Click here to access the dataset on Hugging Face](https://huggingface.co/datasets/Vaibhav7625/crypto_qna_dataset)**
