"""TabICL: a pretrained tabular foundation model. No training; it reads the training table as context."""
import sys
import time

import torch
from tabicl import TabICLClassifier

from .data import FEATURES, ROOT, load, split

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    train, val, test = split(load())
    ctx = train.sample(n, random_state=0) if n else train
    ev = (test.head(500) if n else test)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t = time.time()
    m = TabICLClassifier(device=dev, random_state=0, n_estimators=8).fit(ctx[FEATURES], ctx.dead_10y)
    p = m.predict_proba(ev[FEATURES])[:, 1]
    print(f"{dev}: context {len(ctx)}, scored {len(ev)} in {time.time() - t:.0f}s")
    if not n:
        ev[["seqn"]].assign(p=p).to_csv(ROOT / "models" / "tabicl_preds.csv", index=False)
