"""Fine-tune a small transformer on the frozen split, or score a public detector.

    python -m model_comparison.transformer train distilroberta-base
    python -m model_comparison.transformer reference desklib/ai-text-detector-v1.01
    python -m model_comparison.transformer saved answerdotai/ModernBERT-base --name modernbert

Runs on a free Kaggle or Colab GPU (see transformer_gpu.ipynb) or, slowly, on a
CPU. Writes the same score files as linear.py, so results.py treats all models
alike. A public detector is scored on the original text as well (test_raw).
"""

import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from model_comparison.data import OUT, SEED, load
from model_comparison.results import ATTACKS, save_scores

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# float16 on a GPU; bfloat16 on CPUs, where it is fast with AMX or AVX512.
AMP = {"device_type": DEVICE, "dtype": torch.float16 if DEVICE == "cuda" else torch.bfloat16}


class Desklib(torch.nn.Module):
    """desklib detectors: mean-pooled encoder and one linear output (see their model card)."""

    def __init__(self, name: str) -> None:
        super().__init__()
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.model = AutoModel.from_config(AutoConfig.from_pretrained(name))
        self.classifier = torch.nn.Linear(self.model.config.hidden_size, 1)
        self.load_state_dict(load_file(hf_hub_download(name, "model.safetensors")), strict=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(-1)


class TwoLabel(torch.nn.Module):
    """A sequence classifier, reduced to logit(AI) - logit(human)."""

    def __init__(self, name: str, ai_index: int = 1, dropout: float | None = None) -> None:
        super().__init__()
        self.net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
        if dropout is not None:
            for m in self.net.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.p = dropout
                elif hasattr(m, "dropout_prob"):  # attention keeps its own copy
                    m.dropout_prob = dropout
        self.ai = ai_index

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        z = self.net(input_ids=input_ids, attention_mask=attention_mask).logits
        return z[:, self.ai] - z[:, 1 - self.ai]


def ai_label_index(name: str) -> int:
    """Which output means AI. Public detectors disagree, so refuse to guess."""
    labels = AutoConfig.from_pretrained(name).id2label
    ai = [i for i, v in labels.items() if v.lower() in {"ai", "fake", "chatgpt", "machine"}]
    if len(labels) != 2 or len(ai) != 1:
        raise SystemExit(f"Cannot tell which label of {name} means AI: {labels}")
    return int(ai[0])


def batches(tok: object, texts: list[str], size: int, max_len: int) -> object:
    """Batches of similar length (less padding), with the original positions."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    for i in range(0, len(order), size):
        idx = order[i : i + size]
        enc = tok(
            [texts[j] for j in idx],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        yield idx, enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


@torch.inference_mode()
def score(model: object, tok: object, texts: list[str], max_len: int, size: int = 64) -> np.ndarray:
    model.eval()
    out = np.empty(len(texts))
    for idx, ids, mask in batches(tok, texts, size, max_len):
        with torch.autocast(**AMP):
            out[idx] = model(ids, mask).float().cpu().numpy()
    return out


def fit(model: object, tok: object, d: pd.DataFrame, args: argparse.Namespace) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    texts, y = list(d["text"]), torch.tensor(d["label"].to_numpy(), dtype=torch.float32)
    steps = args.epochs * (len(texts) // args.batch)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm)))
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    rng = np.random.default_rng(args.seed)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    step, t0 = 0, time.time()
    for _ in range(args.epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order) - args.batch + 1, args.batch):
            idx = order[i : i + args.batch]
            enc = tok(
                [texts[j] for j in idx],
                truncation=True,
                max_length=args.max_len,
                padding=True,
                return_tensors="pt",
            ).to(DEVICE)
            with torch.autocast(**AMP):
                loss = loss_fn(
                    model(enc["input_ids"], enc["attention_mask"]).float(), y[idx].to(DEVICE)
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(
                    f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "reference", "saved"))
    ap.add_argument("model")
    ap.add_argument("--name", help="name of the score file; for saved, the folder in models/")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--score-batch", type=int, default=64 if DEVICE == "cuda" else 16)
    ap.add_argument("--dropout", type=float, help="0 doubles the speed on a CPU")
    ap.add_argument("--train-rows", type=int, help="train on a random subset (CPU runs)")
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = OUT / "models" / args.name if args.mode == "saved" else args.model
    tok = AutoTokenizer.from_pretrained(source)
    t0 = time.time()
    train_s = rows = None
    if args.mode == "train":
        model = TwoLabel(args.model, dropout=args.dropout).to(DEVICE)
        train = load("train")
        if args.train_rows:
            # The same number of texts from every domain and label, as far as they go.
            per_cell = args.train_rows // train.groupby(["domain", "label"]).ngroups
            train = train.sample(frac=1, random_state=args.seed)
            train = train.groupby(["domain", "label"]).head(per_cell)
        rows = len(train)
        fit(model, tok, train, args)
        train_s = round(time.time() - t0, 1)
    elif args.mode == "saved":  # trained elsewhere on the whole training split
        model = TwoLabel(source).to(DEVICE)
        rows = len(load("train"))
    elif args.model.startswith("desklib/"):
        model = Desklib(args.model).to(DEVICE)
    else:
        model = TwoLabel(args.model, ai_label_index(args.model)).to(DEVICE)
    texts = {s: list(load(s)["text"]) for s in ("val", "test")}
    if args.mode == "reference":
        # Its best case: ordinary text, as it was trained on. Validation only exists as
        # normalised text, so the cuts can only be used on the normalised form.
        # One line per text, or line breaks could give the source away.
        test = load("test")
        ordinary = test["suite"] != ATTACKS  # attacks don't enter the averages
        texts["test_raw"] = [" ".join(t.split()) for t in test["raw"][ordinary]]
    scores = {}
    for split, t in texts.items():
        scores[split] = score(model, tok, t, args.max_len, args.score_batch)
        print(f"scored {split}: {len(t)} texts, {time.time() - t0:.0f}s", flush=True)
        if args.mode != "train":  # slow on a CPU, so keep each part as it is done
            np.save(OUT / f"partial-{args.name or args.mode}-{split}.npy", scores[split])
    if "test_raw" in scores:
        full = np.zeros(len(ordinary))
        full[ordinary.to_numpy()] = scores["test_raw"]
        scores["test_raw"] = full
    name = args.name or args.model.split("/")[-1]
    params = sum(p.numel() for p in model.parameters())
    if args.mode == "train":
        folder = OUT / "models" / name
        model.net.save_pretrained(folder)
        tok.save_pretrained(folder)
    save_scores(
        name,
        scores,
        {
            "base_model": args.model,
            "train_seconds": train_s,
            "train_rows": rows,
            "settings": vars(args),
            "size_mb": round(params * 4 / 1e6, 1),
        },
    )
    print(name, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
