import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-4B"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,   # ✅ No bitsandbytes
    trust_remote_code=True
)

model.eval()
model.config.use_cache = True


def generate_reasoning_batch(batch_items, max_new_tokens=512):
    prompts = []

    for item in batch_items:
        system = item.get("system")
        instruction = item.get("instruction") or item.get("user") or ""
        
        # Extract answer text (supports string or dict {"content": ...})
        answer = item.get("answer")
        if isinstance(answer, dict):
            answer = answer.get("content", "")
        
        # Detect tool case
        tool_result = None
        if "tool" in item and "return" in item["tool"] and "content" in item["tool"]["return"]:
            tool_result = item["tool"]["return"]["content"]

        # -------- CASE 1: Normal (has system prompt) --------
        if system:
            prompt = f"""
You will be given:
1) the system instruction,
2) the user input,
3) the final answer.

Your task is to generate a clear, explicit, step-by-step reasoning chain that logically leads from the input to the final answer, without referencing hidden chain-of-thought.

Reasoning:
<step-by-step reasoning>

Final Answer:
{answer}

System Instruction:
{system}

User Input:
{instruction}

Target Answer:
{answer}
""".strip()

        # -------- CASE 2: Tool-use (no system but has tool result) --------
        else:
            prompt = f"""
You will be given:
1) the user instruction,
2) a tool-call result returned to the model,
3) the final answer.

Your task is to reconstruct a logically correct reasoning chain that shows how the tool result leads to the final answer. 
Do not reference hidden chain-of-thought. Instead, give a plausible, explicit explanation.

Reasoning:
<step-by-step reasoning>

Final Answer:
{answer}

User Instruction:
{instruction}

Tool Result:
{tool_result}

Target Answer:
{answer}
""".strip()

        messages = [
            {"role": "system", "content": "You generate clear and correct reasoning."},
            {"role": "user", "content": prompt}
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text)

    # ---- Tokenize & Generate ----
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.4,
        top_p=0.95,
        eos_token_id=tokenizer.eos_token_id,
    )

    results = []

    for i in range(len(batch_items)):
        input_len = inputs["input_ids"][i].shape[0]
        generated_ids = outputs[i][input_len:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if "Reasoning:" in text and "Final Answer:" in text:
            reasoning = text.split("Reasoning:", 1)[1].split("Final Answer:", 1)[0].strip()
        else:
            reasoning = text.strip()

        results.append(reasoning)

    return results

from tqdm import tqdm

def process_json_file(file_path, batch_size=8):
    print(f"\n📄 Processing file: {file_path}")

    new_file_path = file_path.replace(".json", "_with_reasoning.json")
    if os.path.exists(new_file_path):
        print(f"⏭️  Skipped: {new_file_path}")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    new_data = []

    temp_file = file_path.replace(".json", "_partial.json")
    start_index = 0
    if os.path.exists(temp_file):
        print(f"🔄 Resuming from: {temp_file}")
        with open(temp_file, "r", encoding="utf-8") as f:
            new_data = json.load(f)
        start_index = len(new_data)

    # ✅ Now batch process
    for i in tqdm(range(start_index, len(data), batch_size), desc="Generating reasoning", unit="batch"):
        batch = data[i:i + batch_size]

        try:
            reasoning_list = generate_reasoning_batch(batch)
        except Exception as e:
            print(f"⚠️ Batch error at {i}: {e}")
            reasoning_list = [f"[ERROR: {e}]" for _ in batch]

        for item, reasoning in zip(batch, reasoning_list):
            item["reasoning_chain"] = reasoning
            new_data.append(item)

        # ✅ Write progress only after each batch (much faster)
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)

    # ✅ Save final output
    with open(new_file_path, "w", encoding="utf-8") as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved final: {new_file_path}")

    if os.path.exists(temp_file):
        os.remove(temp_file)


def walk_folder(folder_path):
    json_files = []

    for root, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.endswith(".json") and not filename.endswith("_with_reasoning.json"):
                json_files.append(os.path.join(root, filename))

    for file_path in tqdm(json_files, desc="Processing JSON files", unit="file"):
        process_json_file(file_path)


if __name__ == "__main__":
    target_folder = "./tool-use"
    walk_folder(target_folder)
