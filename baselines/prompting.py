"""Zero-shot and few-shot Llama 3.2 1B on the test set. GPU required (Colab T4).

    python -m baselines.prompting --mode zero
    python -m baselines.prompting --mode few
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from glc.metrics import load_split, save_preds, score
from glc.prompts import build_messages, parse_answer, pick_shots

MODEL = "unsloth/Llama-3.2-1B-Instruct"   # same weights as Meta's, no access request needed


def generate(conversations, batch_size=32):
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")
    replies = []
    for i in range(0, len(conversations), batch_size):
        batch = tok.apply_chat_template(conversations[i:i + batch_size], add_generation_prompt=True,
                                        return_tensors="pt", padding=True, return_dict=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        replies += tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{len(replies)}/{len(conversations)}", end="\r")
    return replies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zero", "few"], required=True)
    args = parser.parse_args()

    test = load_split("test")
    shots = pick_shots(load_split("train")) if args.mode == "few" else None
    conversations = [build_messages(d, shots) for d in test["description"]]
    replies = generate(conversations)

    # TODO 1: preds = parse_answer of each reply, using "" when it returns None
    preds = [parse_answer(r) or "" for r in replies]
    
    
    # TODO 2: save_preds(f"{args.mode}_shot", test, preds); print accuracy, macro-F1,
    #         and the invalid rate (share of preds that are "")
    #         plus print 5 replies that were invalid, so you can see what the model said
    preds = [parse_answer(r) or "" for r in replies]
    save_preds(f"{args.mode}_shot", test, preds)
    test_scores = score(test["account"], preds)
    print(f"Test accuracy={test_scores['accuracy']:.4f}, macro-F1={test_scores['macro_f1']:.4f}")
    invalid_rate = sum(p == "" for p in preds) / len(preds)
    print(f"Invalid rate={invalid_rate:.4f}")
    invalid_replies = [(r, p) for r, p in zip(replies, preds) if p == ""][:5]
    for r, p in invalid_replies:
        print(f"Invalid reply: {r!r} -> {p!r}")
    


if __name__ == "__main__":
    main()