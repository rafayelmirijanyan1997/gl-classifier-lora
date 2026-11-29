| Approach                                                        |   Accuracy |   Macro-F1 | Invalid   | p50 latency   | Throughput   | Cost per 1,000   |
|:----------------------------------------------------------------|-----------:|-----------:|:----------|:--------------|:-------------|:-----------------|
| Llama 3.2 1B, zero-shot                                         |      0.051 |      0.047 | 27.3%     | 55.1 ms       | 104 req/s    | $0.00093         |
| Llama 3.2 1B, 5-shot                                            |      0.199 |      0.164 | 0.0%      | 76.7 ms       | 112 req/s    | $0.00087         |
| TF-IDF + logistic regression                                    |      0.387 |      0.403 | 0.0%      | 0.3 ms        | 43011 req/s  | under $0.00001   |
| Llama 3.2 1B + QLoRA r32 (chosen on val)                        |      0.576 |      0.537 | 0.0%      | 51.1 ms       | 105 req/s    | $0.00093         |
| Llama 3.2 1B + QLoRA r16 (not selected; shown for transparency) |      0.645 |      0.618 | 0.1%      | —             | —            | —                |