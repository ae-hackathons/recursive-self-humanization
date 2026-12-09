| source | n | Pangram AI label % | Pangram mixed % | Pangram human % | mean fraction_ai | texts flagged humanized % | RoBERTa median | RoBERTa < 50% | 3B median | 3B < 50% |
|---|---|---|---|---|---|---|---|---|---|---|
| gen0 | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.8 | 0% | 100.0 | 0% |
| gen1_sft_v1 | 25 | 100 | 0 | 0 | 1.00 | 0 | 15.7 | 80% | 99.7 | 8% |
| control_sft_v1 | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.5 | 20% | 100.0 | 0% |
| writer_abstract_step0 | 25 | 64 | 0 | 36 | 0.64 | 12 | 33.5 | 56% | 69.7 | 40% |
| runA_step50 | 23 | 91 | 9 | 0 | 0.97 | 13 | 5.1 | 91% | 35.2 | 61% |

Pangram labels: prediction_short. Run: {"model": "pangram-4", "new_calls": 123, "run_spend_usd": "20.10000", "stopped": "cap reached before runA_step50/p0387_s3: spent 49.60000", "cap_usd": "50.05000"}
