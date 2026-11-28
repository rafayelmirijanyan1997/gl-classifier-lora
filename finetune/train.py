"""QLoRA fine-tune of Llama 3.2 1B Instruct with Unsloth. GPU required.

    python -m finetune.train --rank 16
    python -m finetune.train --rank 16 --epochs 1 --name r16_e1
"""

import argparse
import csv
import time
from pathlib import Path

from unsloth import FastLanguageModel, is_bfloat16_supported   # must come before trl
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from glc.metrics import load_split
from glc.prompts import training_messages

MODEL = "unsloth/Llama-3.2-1B-Instruct"


def to_dataset(df, tok):
    texts = [tok.apply_chat_template(training_messages(d, a), tokenize=False)
             for d, a in zip(df["description"], df["account"])]
    return Dataset.from_dict({"text": texts})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--name", help="run name, used for the adapter folder (default: r<rank>)")
    args = parser.parse_args()
    name = args.name or f"r{args.rank}"

    # 1. Base model, frozen and stored in 4-bit (the "Q" in QLoRA)
    model, tok = FastLanguageModel.from_pretrained(MODEL, max_seq_length=1024, load_in_4bit=True)

    # 2. LoRA adapters on every attention and MLP projection
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=42)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    trainer = SFTTrainer(
        model=model, tokenizer=tok,
        train_dataset=to_dataset(load_split("train"), tok),
        eval_dataset=to_dataset(load_split("val"), tok),
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=16,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_steps=10,
            optim="adamw_8bit",
            fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),  # T4 has no bf16
            logging_steps=10, eval_strategy="steps", eval_steps=100,
            save_strategy="no", output_dir="outputs", report_to="none", seed=42))

    # 3. Loss on the answer only
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n")

    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    print(f"trained in {minutes:.1f} min")

    # 4. Save the adapter and the loss history (for your README's loss curve)
    out = f"adapters/{name}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    import pandas as pd
    pd.DataFrame(trainer.state.log_history).to_csv(f"results/loss_{name}.csv", index=False)
    print("saved", out)

    # 5. One row per run in results/runs.csv: the start of your variant table
    val_loss = [r["eval_loss"] for r in trainer.state.log_history if "eval_loss" in r][-1]
    runs = Path("results/runs.csv")
    new = not runs.exists()
    with runs.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "rank", "epochs", "lr", "trainable_params", "train_minutes", "final_val_loss"])
        w.writerow([name, args.rank, args.epochs, args.lr, trainable, f"{minutes:.1f}", f"{val_loss:.4f}"])


if __name__ == "__main__":
    main()