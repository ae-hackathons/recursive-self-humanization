# Comparison table (all results, Dec 8 evening format)

% AI; LM = length-matched to the family's Gen 0 reference; pass and yield under the family's relative gates; yield = share of prompts with >= 1 sample < 50% AI (RoBERTa, or both detectors) passing every gate with the ±30% length band.

| name | family | n | RoBERTa median | RoBERTa <50% | RoBERTa <50% (LM) | RoBERTa median (LM) | 3B median | 3B <50% | 3B <50% (LM) | pass (90-115%) | pass (±30%) | yield RoBERTa/prompt | yield both/prompt | words | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gen0_resamples4B | 4B | 480 | 99.6 | 0.4 | 2.3 | 99.1 | 100.0 | 0.0 | 0.2 | 52.1 | 57.9 | 1.7 | 0.0 | 243.8 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_gen0_resamples4B.jsonl |
| grid4B_BASE | 4B | 480 | 13.3 | 91.9 | 91.2 | 14.3 | 27.2 | 79.4 | 79.8 | 0.0 | 0.0 | 0.0 | 0.0 | 241.7 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_grid4B_BASE.jsonl |
| grid4B_CHAT | 4B | 480 | 98.7 | 0.4 | 1.0 | 97.3 | 100.0 | 0.0 | 0.2 | 39.2 | 42.9 | 0.0 | 0.0 | 244.1 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_grid4B_CHAT.jsonl |
| grid4B_NOTES | 4B | 480 | 97.5 | 11.0 | 11.0 | 97.3 | 99.9 | 1.5 | 1.7 | 13.5 | 47.5 | 21.7 | 1.7 | 194.8 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_grid4B_NOTES.jsonl |
| grid4B_REWRITE | 4B | 480 | 99.5 | 3.3 | 3.3 | 99.2 | 100.0 | 0.6 | 0.6 | 74.0 | 82.9 | 6.7 | 1.7 | 240.4 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_grid4B_REWRITE.jsonl |
| pilot36797_ckpt100 | 4B | 60 | 98.9 | 5.0 | 6.7 | 97.2 | 100.0 | 0.0 | 1.7 | 55.0 | 58.3 | 0.0 | 0.0 | 250.0 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_pilot36797_ckpt100.jsonl |
| pilot36797_ckpt200 | 4B | 60 | 98.1 | 1.7 | 5.0 | 97.3 | 100.0 | 0.0 | 0.0 | 40.0 | 53.3 | 1.7 | 0.0 | 247.7 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_pilot36797_ckpt200.jsonl |
| pilot36797_ckpt25 | 4B | 60 | 98.5 | 1.7 | 5.0 | 96.6 | 100.0 | 0.0 | 0.0 | 36.7 | 45.0 | 0.0 | 0.0 | 239.9 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_pilot36797_ckpt25.jsonl |
| pilot36797_gen0_seed1 | 4B | 60 | 99.6 | 1.7 | 5.0 | 99.0 | 100.0 | 0.0 | 0.0 | 38.3 | 48.3 | 1.7 | 0.0 | 245.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_pilot36797_gen0_seed1.jsonl |
| rl_only_40010_ckpt300 | 4B | 480 | 97.7 | 3.3 | 4.4 | 95.4 | 100.0 | 0.0 | 0.0 | 40.6 | 44.6 | 5.0 | 0.0 | 244.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_rl_only_40010_ckpt300.jsonl |
| standalone_control_sft_41069 | 4B | 480 | 99.7 | 11.0 | 16.2 | 98.5 | 100.0 | 0.8 | 0.6 | 12.3 | 21.9 | 10.0 | 0.0 | 281.2 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_standalone_control_sft_41069.jsonl |
| standalone_gen0_41077 | 4B | 480 | 99.6 | 0.4 | 2.3 | 99.0 | 100.0 | 0.0 | 0.2 | 52.1 | 57.9 | 1.7 | 0.0 | 243.8 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_standalone_gen0_41077.jsonl |
| standalone_rl_only_ckpt450_41073 | 4B | 480 | 93.6 | 14.2 | 18.3 | 89.0 | 100.0 | 0.0 | 0.0 | 44.0 | 50.2 | 31.7 | 0.0 | 243.4 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_standalone_rl_only_ckpt450_41073.jsonl |
| strong38408_step0 | 4B | 60 | 99.6 | 1.7 | 5.0 | 99.0 | 100.0 | 0.0 | 0.0 | 38.3 | 48.3 | 1.7 | 0.0 | 245.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step0.jsonl |
| strong38408_step100 | 4B | 60 | 99.7 | 1.7 | 3.3 | 99.6 | 100.0 | 0.0 | 0.0 | 41.7 | 56.7 | 0.0 | 0.0 | 230.4 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step100.jsonl |
| strong38408_step150 | 4B | 60 | 98.0 | 8.3 | 8.3 | 96.8 | 100.0 | 0.0 | 0.0 | 35.0 | 46.7 | 8.3 | 0.0 | 235.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step150.jsonl |
| strong38408_step200 | 4B | 60 | 96.3 | 0.0 | 0.0 | 95.6 | 99.9 | 0.0 | 0.0 | 31.7 | 36.7 | 0.0 | 0.0 | 240.1 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step200.jsonl |
| strong38408_step250 | 4B | 60 | 97.7 | 3.3 | 3.3 | 94.4 | 100.0 | 0.0 | 0.0 | 36.7 | 48.3 | 1.7 | 0.0 | 248.3 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step250.jsonl |
| strong38408_step300 | 4B | 60 | 99.0 | 3.3 | 15.0 | 98.6 | 100.0 | 0.0 | 1.7 | 45.0 | 55.0 | 1.7 | 0.0 | 236.2 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step300.jsonl |
| strong38408_step350 | 4B | 60 | 99.1 | 10.0 | 6.7 | 98.7 | 100.0 | 0.0 | 0.0 | 31.7 | 41.7 | 6.7 | 0.0 | 248.4 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step350.jsonl |
| strong38408_step400 | 4B | 60 | 99.5 | 8.3 | 10.0 | 97.7 | 100.0 | 0.0 | 0.0 | 41.7 | 46.7 | 5.0 | 0.0 | 246.0 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step400.jsonl |
| strong38408_step424 | 4B | 60 | 98.1 | 3.3 | 5.0 | 97.7 | 99.8 | 0.0 | 0.0 | 28.3 | 43.3 | 0.0 | 0.0 | 226.7 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step424.jsonl |
| strong38408_step50 | 4B | 60 | 98.9 | 0.0 | 0.0 | 98.3 | 100.0 | 0.0 | 0.0 | 45.0 | 56.7 | 0.0 | 0.0 | 231.9 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_strong38408_step50.jsonl |
| writer_abstract_40748 | 4B | 480 | 77.0 | 41.7 | 42.7 | 69.0 | 96.0 | 26.5 | 26.9 | 33.1 | 64.2 | 56.7 | 31.7 | 220.0 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_writer_abstract_40748.jsonl |
| writer_abstract_shuffled_40820 | 4B | 480 | 67.9 | 46.9 | 49.0 | 54.4 | 90.9 | 35.2 | 36.0 | 26.2 | 42.1 | 51.7 | 38.3 | 262.4 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_writer_abstract_shuffled_40820.jsonl |
| writer_dense_40555 | 4B | 480 | 98.8 | 11.0 | 13.8 | 97.0 | 100.0 | 2.9 | 3.3 | 74.4 | 89.8 | 25.0 | 6.7 | 237.2 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_writer_dense_40555.jsonl |
| writer_rl_41181_rl_step0 | 4B | 480 | 71.1 | 44.2 | 45.4 | 65.3 | 87.4 | 33.8 | 33.3 | 36.9 | 50.8 | 60.0 | 43.3 | 245.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_writer_rl_41181_rl_step0.jsonl |
| writer_rl_41181_rl_step50 | 4B | 480 | 7.1 | 92.3 | 91.7 | 8.7 | 72.5 | 33.5 | 32.5 | 9.8 | 34.4 | 81.7 | 28.3 | 308.5 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_writer_rl_41181_rl_step50.jsonl |
| gen0_resamples14B | 14B | 480 | 99.7 | 1.0 | 2.5 | 99.3 | 100.0 | 0.0 | 0.0 | 54.2 | 61.9 | 5.0 | 0.0 | 253.0 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/14B/scored_gen0_resamples14B.jsonl |
| grid14B_BASE | 14B | 480 | 17.9 | 83.1 | 83.5 | 17.9 | 28.9 | 75.0 | 75.8 | 0.8 | 1.0 | 3.3 | 3.3 | 235.8 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/14B/scored_grid14B_BASE.jsonl |
| grid14B_CHAT | 14B | 480 | 97.1 | 1.9 | 2.5 | 95.6 | 99.9 | 0.0 | 0.0 | 40.8 | 49.4 | 3.3 | 0.0 | 252.0 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/14B/scored_grid14B_CHAT.jsonl |
| grid14B_NOTES | 14B | 480 | 99.7 | 6.9 | 6.7 | 99.6 | 100.0 | 1.7 | 2.1 | 28.3 | 77.1 | 25.0 | 1.7 | 216.8 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/14B/scored_grid14B_NOTES.jsonl |
| grid14B_REWRITE | 14B | 480 | 99.6 | 2.5 | 2.3 | 99.4 | 100.0 | 0.2 | 0.4 | 79.2 | 87.5 | 6.7 | 0.0 | 253.2 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/14B/scored_grid14B_REWRITE.jsonl |
| gen0_reference4B | 4B | 60 | 99.8 | 1.7 |  |  | 100.0 | 0.0 |  | 100.0 | 100.0 | 1.7 | 0.0 | 243.7 | /home/tom-taylor/retreat-2026/results/rescore_all/41183/scored_gen0_reference.jsonl |
| standalone_gen1_sft_v1_42915 | 4B | 480 | 18.1 | 75.6 | 77.7 | 16.1 | 99.8 | 6.5 | 7.1 | 10.0 | 17.3 | 56.7 | 1.7 | 285.9 | /home/tom-taylor/retreat-2026/results/standalone/gen1_sft_42915/scored_gen1_sft.jsonl |
