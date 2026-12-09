| source | n | Pangram AI label % | Pangram mixed % | Pangram human % | mean fraction_ai | texts flagged humanized % | RoBERTa median | RoBERTa < 50% | 3B median | 3B < 50% |
|---|---|---|---|---|---|---|---|---|---|---|
| gen0_14B | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.8 | 0% | 100.0 | 0% |
| l3_gen1_14B | 25 | 100 | 0 | 0 | 1.00 | 0 | 6.9 | 96% | 78.8 | 16% |
| l3_control_14B | 25 | 96 | 0 | 4 | 0.96 | 0 | 38.4 | 60% | 100.0 | 0% |
| human_4B | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.1 | 16% | 100.0 | 8% |
| self_4B | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.8 | 0% | 100.0 | 0% |
| gen1_sft_v2_R5 | 25 | 100 | 0 | 0 | 1.00 | 0 | 10.8 | 84% | 85.3 | 16% |
| gen1_sft_v2_hc | 25 | 100 | 0 | 0 | 1.00 | 0 | 12.4 | 80% | 95.6 | 8% |
| gen0_4B | 25 | 100 | 0 | 0 | 1.00 | 0 | 99.8 | 0% | 100.0 | 0% |

Pangram labels: prediction_short. Run: {"model": "pangram-4", "new_calls": 175, "run_spend_usd": "27.20000", "stopped": null, "cap_usd": "78.15000"}
