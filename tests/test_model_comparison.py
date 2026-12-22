import numpy as np

from model_comparison.data import grouped_split
from model_comparison.results import choose_cuts, decide


def test_no_group_is_on_two_sides():
    groups = np.r_[np.zeros(500, int), np.repeat(np.arange(1, 1001), 3)]
    split = grouped_split(groups)
    sides = {k: set(groups[v]) for k, v in split.items()}
    assert not sides["train"] & sides["val"]
    assert not sides["train"] & sides["test"]
    assert not sides["val"] & sides["test"]
    assert 0 in sides["train"]  # the chained group never reaches the held-out sets


def test_ai_cut_holds_in_the_worst_domain():
    rng = np.random.default_rng(0)
    easy, hard = rng.normal(-3, 1, 2000), rng.normal(0, 1, 2000)
    ai = rng.normal(4, 1, 2000)
    s = np.r_[easy, hard, ai]
    y = np.r_[np.zeros(4000), np.ones(2000)]
    d = np.r_[["easy"] * 2000, ["hard"] * 2000, ["easy"] * 2000]
    human_cut, ai_cut = choose_cuts(s, y, d)
    assert (hard > ai_cut).mean() <= 0.01
    assert (easy > ai_cut).mean() <= (hard > ai_cut).mean()
    assert (ai < human_cut).mean() <= 0.01


def test_not_sure_between_the_cuts_even_when_they_cross():
    s = np.array([-1.0, 0.0, 1.0])
    assert decide(s, -0.5, 0.5).tolist() == [0, -1, 1]
    assert decide(s, 0.5, -0.5).tolist() == [0, -1, 1]
