"""Score the model the vLLM server is serving on the test set (needs a running server).

    python -m bench.check_served

Used to confirm the merged model matches the evaluation exactly.
"""

import httpx
from glc.metrics import load_split, score
from glc.prompts import build_messages, parse_answer

test = load_split("test")
preds = []
with httpx.Client(timeout=60) as c:
    for d in test["description"]:
        r = c.post("http://localhost:8000/v1/chat/completions",
                   json={"model": "gl", "messages": build_messages(d), "temperature": 0, "max_tokens": 16})
        preds.append(parse_answer(r.json()["choices"][0]["message"]["content"]) or "")
s = score(test["account"], preds)
print(f"merged r32 via vLLM: accuracy {s['accuracy']:.4f}, macro-F1 {s['macro_f1']:.4f}, "
      f"invalid {sum(p == '' for p in preds) / len(preds):.4f}")
