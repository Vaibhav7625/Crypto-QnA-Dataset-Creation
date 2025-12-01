import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from rich.console import Console
from rich.progress import track

console = Console()

def load_data(input_file):
    """Load JSONL data from input file"""
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def setup_reward_model():
    """Initialize the reward model and tokenizer"""
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        reward_model_name = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
        
        console.print(f"[blue]Loading reward model: {reward_model_name}[/blue]")
        console.print(f"[blue]Using device: {device}[/blue]")
        
        tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
        reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_name).to(device)
        reward_model.eval()
        
        return tokenizer, reward_model, device
    except Exception as e:
        console.print(f"[red]Error setting up reward model: {e}[/red]")
        raise

def process_data(input_file, output_file, batch_size=8):
    """Process the input data and save best responses per batch (streaming)"""

    # Load data
    console.print(f"[green]Loading data from {input_file}[/green]")
    data = load_data(input_file)
    console.print(f"[green]Loaded {len(data)} question-response pairs[/green]")

    # Setup reward model
    tokenizer, reward_model, device = setup_reward_model()

    # Prepare question/response lists
    all_questions = []
    all_responses = []
    item_refs = []

    for i, item in enumerate(data):
        question = item["question"]
        for response_key in ["response_a", "response_b"]:
            if response_key in item["responses"]:
                all_questions.append(question)
                all_responses.append(item["responses"][response_key]["response"])
                item_refs.append((i, response_key))

    console.print(f"[blue]Scoring {len(all_questions)} total responses...[/blue]")

    # Clear file before writing
    open(output_file, "w", encoding="utf-8").close()

    count = 0
    # Process in batches and write results immediately
    for start in track(range(0, len(all_questions), batch_size), description="Scoring responses..."):
        end = min(start + batch_size, len(all_questions))
        q_batch = all_questions[start:end]
        r_batch = all_responses[start:end]
        batch_refs = item_refs[start:end]

        try:
            inputs = tokenizer(
                q_batch,
                r_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)

            with torch.no_grad():
                logits = reward_model(**inputs).logits
                scores = torch.sigmoid(logits).cpu().numpy().squeeze()

            if len(q_batch) == 1:
                scores = [scores]
        except Exception as e:
            console.print(f"[yellow]Warning: Error scoring batch {start}-{end}: {e}[/yellow]")
            scores = [0.0] * len(q_batch)

        # Assign scores for this batch
        for (item_idx, response_key), score in zip(batch_refs, scores):
            data[item_idx]["responses"][response_key]["score"] = float(score)

        # Select best responses for this batch and write to file
        with open(output_file, "a", encoding="utf-8") as f:
            for idx in set([ref[0] for ref in batch_refs]):  # unique questions in this batch
                question = data[idx]["question"]
                responses = data[idx]["responses"]

                best_response_key = max(responses, key=lambda k: responses[k].get("score", 0.0))
                best_response = {
                    "question": question,
                    "answer": responses[best_response_key]["response"]
                }
                f.write(json.dumps(best_response) + "\n")
                count += 1
                console.print(f"[cyan]Saved {count}/{len(data)} -> {question[:60]}...[/cyan]")

    console.print(f"[bold green]✅ Processing complete! {count} responses saved to {output_file}[/bold green]")

def main():
    input_file = "dataset-versions\duplicates-removal\cleaned_synthetic_data_deduplicated.jsonl"
    output_file = "dataset-versions\scoring-filtering\best_responses_filtered.jsonl"
    batch_size = 8

    console.print(f"[cyan]Input file: {input_file}[/cyan]")
    console.print(f"[cyan]Output file: {output_file}[/cyan]")
    console.print(f"[cyan]Batch size: {batch_size}[/cyan]")

    try:
        process_data(input_file, output_file, batch_size)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
