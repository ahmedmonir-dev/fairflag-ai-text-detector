"""Does a linear model still work on a kind of writing, or a generator, it never saw?

Each run removes one domain (or one generator) from training and from the cuts,
then reads the result on validation texts of exactly that domain or generator.

    python -m model_comparison.leave_out linear_wc
"""

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model_comparison.data import OUT, load
from model_comparison.linear import CurrentRecipe, word_char_model
from model_comparison.results import choose_cuts, decide


def run(name: str, column: str, value: str, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    # Human texts have no generator, so leaving one out only removes AI texts.
    keep_t = (train[column] != value) | ((column == "generator") & (train["label"] == 0))
    keep_v = (val[column] != value) | ((column == "generator") & (val["label"] == 0))
    model = CurrentRecipe() if name == "svm_recipe" else word_char_model()
    model.fit(list(train["text"][keep_t]), train["label"][keep_t].to_numpy())
    s = np.asarray(model.decision_function(list(val["text"])))
    y, d = val["label"].to_numpy(), val["domain"].to_numpy()
    k = keep_v.to_numpy()
    got = decide(s, *choose_cuts(s[k], y[k], d[k]))
    out = {"left_out": f"{column}: {value}"}
    for label, key in ((0, "human"), (1, "ai")):
        g = got[~k & (y == label)]
        if len(g):
            out |= {f"{key}_n": len(g), f"{key}_said_ai": float((g == 1).mean())}
            out |= {f"{key}_said_human": float((g == 0).mean())}
    print(out, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", choices=("svm_recipe", "linear_wc"))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    train, val = load("train"), load("val")
    ai = val[val["label"] == 1]
    todo = [("domain", v) for v in sorted(val["domain"].unique())]
    todo += [("generator", v) for v in sorted(ai["generator"].unique()) if v != "unknown"]
    rows = Parallel(args.jobs)(delayed(run)(args.name, c, v, train, val) for c, v in todo)
    (OUT / f"leave_out_{args.name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
