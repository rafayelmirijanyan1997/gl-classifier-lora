| Approach                                 |   Accuracy |   Macro-F1 | Invalid   |
|:-----------------------------------------|-----------:|-----------:|:----------|
| Llama 3.2 1B, zero-shot                  |      0.051 |      0.047 | 27.3%     |
| Llama 3.2 1B, 5-shot                     |      0.199 |      0.164 | 0.0%      |
| TF-IDF + logistic regression             |      0.387 |      0.403 | 0.0%      |
| Llama 3.2 1B + QLoRA r32 (chosen on val) |      0.576 |      0.537 | 0.0%      |
| Llama 3.2 1B + QLoRA r16                 |      0.645 |      0.618 | 0.1%      |