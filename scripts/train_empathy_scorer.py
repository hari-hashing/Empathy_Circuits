"""Fine-tune a RoBERTa empathy scorer from YOUR labelled CSV (columns: text,label).

The paper evaluates empathy with "a trained RoBERTa-based reward model" but does not name the checkpoint or its training data.
This script trains one from a CSV you supply (e.g. responses annotated for empathy under a licence you hold):
  label in {0,1}  -> binary classifier (score = P(label=1));   label real-valued -> regressor.
Then run experiments with:  --scorer roberta --empathy_model <output_dir>
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--base", default="roberta-base")
    ap.add_argument("--out", default="checkpoints/empathy_scorer")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    df = pd.read_csv(a.csv)
    regression = not set(df["label"].unique()) <= {0, 1}
    tr, va = train_test_split(df, test_size=0.1, random_state=a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1 if regression else 2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    def batches(d, shuffle):
        d = d.sample(frac=1.0, random_state=a.seed) if shuffle else d
        for i in range(0, len(d), a.bs):
            c = d.iloc[i:i + a.bs]
            enc = tok(c["text"].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            y = torch.tensor(c["label"].values, dtype=torch.float if regression else torch.long, device=dev)
            yield enc, y

    for ep in range(a.epochs):
        model.train()
        for enc, y in batches(tr, True):
            out = model(**enc).logits
            loss = torch.nn.functional.mse_loss(out[:, 0], y) if regression else torch.nn.functional.cross_entropy(out, y)
            loss.backward(); opt.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad():
            errs, n = 0.0, 0
            for enc, y in batches(va, False):
                out = model(**enc).logits
                errs += float(((out[:, 0] - y) ** 2).sum()) if regression else float((out.argmax(-1) != y).sum())
                n += len(y)
        print(f"epoch {ep}: val {'MSE' if regression else 'error rate'} = {errs / n:.4f}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
