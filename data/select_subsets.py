"""Fixed, disjoint subsets of the train split for reward calibration and the pre-RL
signal check (seeded). Eval prompts are never used to set reward thresholds.

  python data/select_subsets.py   # writes data/prompts/train_calib60.jsonl, train_signal30.jsonl
"""

import json
import random
from pathlib import Path

SEED = 7
HERE = Path(__file__).resolve().parent / "prompts"

rows = [json.loads(line) for line in open(HERE / "train.jsonl")]
order = list(range(len(rows)))
random.Random(SEED).shuffle(order)
for name, idx in (("train_calib60", order[:60]), ("train_signal30", order[60:90])):
    with open(HERE / f"{name}.jsonl", "w") as f:
        for i in sorted(idx):
            f.write(json.dumps(rows[i]) + "\n")
    print(name, len(idx))
