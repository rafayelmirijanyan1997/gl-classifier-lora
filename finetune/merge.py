"""Fold the r32 LoRA adapter into the base weights for faster serving.

    python finetune/merge.py      (run from the repo root; writes merged/r32)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B-Instruct", dtype=torch.float16)
model = PeftModel.from_pretrained(base, "adapters/r32").merge_and_unload()   # fold A×B into the weights
model.save_pretrained("merged/r32")
AutoTokenizer.from_pretrained("adapters/r32").save_pretrained("merged/r32")
print("merged OK")
