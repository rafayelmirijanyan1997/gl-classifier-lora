# gl-classifier-lora

Can a small open model, fine-tuned for a few minutes on a free GPU, beat cheaper options at a real bookkeeping task?

The task: take a raw bank description like `PURCHASE AUTHORIZED ON 04/09 STARBUCKS STORE 1234 SEATTLE WA` and pick the right ledger account out of 20 (Meals and Entertainment, Software Subscriptions, Payroll Taxes, ...).

I compared four approaches on the same test set:

- TF-IDF + logistic regression (classic ML)
- Llama 3.2 1B Instruct, zero-shot
- Llama 3.2 1B Instruct, 5-shot
- Llama 3.2 1B Instruct fine-tuned with QLoRA (Unsloth), served with vLLM

## Result

Fine-tuning took 13 minutes on a free Colab T4 and raised macro-F1 from 0.16 (5-shot) and 0.40 (TF-IDF) to 0.54. Merged and served with vLLM, it answers in 51 ms and costs about $0.0009 per 1,000 transactions.

| Approach | Accuracy | Macro-F1 | Invalid answers | p50 latency | Throughput | Cost per 1,000 |
|---|---|---|---|---|---|---|
| Llama 3.2 1B, zero-shot | 0.051 | 0.047 | 27.3% | 55 ms | 104 req/s | $0.00093 |
| Llama 3.2 1B, 5-shot | 0.199 | 0.164 | 0% | 77 ms | 112 req/s | $0.00087 |
| TF-IDF + logistic regression | 0.387 | 0.403 | 0% | 0.3 ms (CPU) | 43,011 req/s | under $0.00001 |
| **QLoRA r32 (chosen on validation)** | **0.576** | **0.537** | **0%** | **51 ms** | **105 req/s** | **$0.00093** |
| QLoRA r16 (not selected, shown for transparency) | 0.645 | 0.618 | 0.1% | – | – | – |

The test set only has merchants the models never saw in training. Latency is a single request; throughput is the best of concurrency 1, 8 and 32. Cost assumes $0.35/hour for a T4 and $0.04/hour for one CPU core. r16 wasn't load-tested, but merged it's the same size as r32, so speed and cost would be the same.

The trained adapter is on Hugging Face: [rafayelmirijanyan/gl-classifier-lora-r32](https://huggingface.co/rafayelmirijanyan/gl-classifier-lora-r32)

## How it works

**Data.** Bank data is private, so I wrote a generator (`data/generate.py`): 20 accounts, about 8 merchants each, and a couple of real-looking spellings per merchant (`SOUTHWES 5268841`, `MSFT *AZURE`). Each spelling goes through bank-style templates (`POS ...`, `ACH DEBIT ...`, `REMOTE DEPOSIT ...`), and some get truncated or turned into refunds. 8,000 rows in total.

The important part is the split. I split **by merchant**, not by row: every Starbucks row is in train, or val, or test, never two of them. A brand that shows up under several accounts (Amazon, Google, Microsoft, Gusto) stays together too. With a random split the models could just memorise merchant names, and the scores would look much better than they really are. Final split: 6,008 / 954 / 1,038 rows, 107 / 17 / 18 merchants.

**Baselines.** TF-IDF uses character 2–5-grams, so truncated names still partly match, and C was picked on validation. The prompting baselines use the exact prompt the fine-tuned model was later trained on (`glc/prompts.py`), so the only difference is the training.

**Fine-tuning.** QLoRA on Llama 3.2 1B Instruct: the base model is frozen in 4-bit and only the LoRA matrices train (11M parameters at rank 16, 23M at rank 32, out of 1.2B). The loss is computed on the answer only, not the prompt. I tried four variants and picked the best on **validation**:

| Run | Rank | Epochs | Val macro-F1 | Training time |
|---|---|---|---|---|
| r8 | 8 | 2 | 0.682 | 12.7 min |
| r16 | 16 | 2 | 0.706 | 12.6 min |
| r16_e1 | 16 | 1 | 0.718 | 6.5 min |
| r32 | 32 | 2 | **0.780** | 12.8 min |

**Serving.** vLLM on the same T4, load-tested with 500 requests at concurrency 1, 8 and 32 (`bench/load_test.py`).

## What I found

- **Fine-tuning is what makes the small model useful.** Zero-shot was at chance level (macro-F1 0.047), and 27% of its answers weren't account names at all: it echoed the merchant ("FreshBooks") or started explaining ("Deposits are typically recorded in..."). After fine-tuning it beats TF-IDF by 0.13 and never invents an account.
- **Few-shot fixed the format, not the understanding.** Five examples took invalid answers from 27% to 0%, but macro-F1 only reached 0.16, well under TF-IDF.
- **One epoch was enough.** Validation loss stopped improving about a quarter of the way through training. r16 with 1 epoch matched 2 epochs (0.718 vs 0.706) in half the time.
- **Serve it merged.** Run as a separate LoRA adapter, the model was the slowest of the LLM options (161 ms, 68 req/s). After merging the adapter into the weights, it was the fastest at low load (51 ms, 105 req/s), and its test scores were exactly the same.
- **Cost isn't really the question.** All the LLM options cost about $0.93 per million transactions. TF-IDF is thousands of times cheaper. The real trade-off is whether 0.54 vs 0.40 macro-F1 on new vendors is worth running a GPU.

## Evaluation noise

r32 won on validation (0.780), so it's the model I report. On test it scored 0.537, while r16, which I had scored on test earlier, got 0.618. I didn't switch to r16 after seeing that, because that would mean picking the model with the test set.

The reason is that each account has only about one merchant in test, so an account's F1 mostly depends on a single merchant. r16 and r32 agree on most of them. The whole gap comes from 7 of the 20 test merchants flipping: r32 got TARGET, PAYPAL, PROGRESSIVE, AVIS and Azure worse, and FRESHBOOKS and JLL much better. With validation and test this small, the rank comparison isn't conclusive. Fine-tuning beating the baselines holds either way.

## Errors

The [confusion matrix](results/confusion_ft_r32.png) shows three kinds of mistakes:

1. **Policy the model can't know.** AVIS goes to Vehicle Expenses (my rule says rental cars are Travel), and Home Depot goes to Office Supplies (my rule says Repairs). The model knows what these businesses are, just not my accounting rules.
2. **Names it doesn't recognise.** GENERAL ASSEMBLY (a coding school) goes to Utilities in 60 of 64 rows.
3. **Neighbouring accounts.** Azure goes to Software Subscriptions instead of Cloud Hosting, and PayPal deposits go to Service Revenue instead of Product Revenue.

The smaller adapters also sometimes made up account names ("Restaurant Expenses", "Project Management Software"). r32 never did.

## Limitations

- The data is synthetic. Real statements are messier, and this hasn't been tested on any.
- Only about 18 merchants in test, so scores move a lot depending on which merchants land there.
- US-style descriptions and one fixed chart of 20 accounts.
- The T4 price is an assumption; it varies by provider.

## Reproduce

On a laptop (no GPU):

```bash
pip install -r requirements.txt
python -m data.generate           # writes data/train.csv, val.csv, test.csv
python -m baselines.tfidf
```

On Colab with a T4:

```bash
pip install unsloth faker
python -m baselines.prompting --mode zero
python -m baselines.prompting --mode few
python -m finetune.train --rank 32 --name r32
python -m baselines.prompting --mode ft --adapter adapters/r32 --split val    # compare variants on val
python -m baselines.prompting --mode ft --adapter adapters/r32               # test, once
```

Serving (in a fresh runtime; vLLM gets its own environment because it needs exactly torch 2.14.0):

```bash
pip install uv && uv venv /content/vllm-env --python 3.12
uv pip install --python /content/vllm-env/bin/python vllm peft
/content/vllm-env/bin/python finetune/merge.py        # writes merged/r32
/content/vllm-env/bin/vllm serve merged/r32 --served-model-name gl --dtype half --max-model-len 2048 &
python -m bench.load_test --name ft_r32_merged --model gl
python -m bench.check_served                         # confirms the served model scores the same
```

Then, back on the laptop: `python -m eval.report` rebuilds the table, the per-account F1 and the confusion matrix from `results/`.
