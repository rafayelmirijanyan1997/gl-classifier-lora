"""QLoRA fine-tune of Llama 3.2 1B Instruct with Unsloth. GPU required.

    python -m finetune.train --rank 16
"""

import argparse
import time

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
    args = parser.parse_args()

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
            warmup_ratio=0.03,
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
    print(f"trained in {(time.time() - start) / 60:.1f} min")

    # 4. Save the adapter and the loss history (for your README's loss curve)
    out = f"adapters/r{args.rank}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    import pandas as pd
    pd.DataFrame(trainer.state.log_history).to_csv(f"results/loss_r{args.rank}.csv", index=False)
    print("saved", out)


if __name__ == "__main__":
    main()