import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from model import build, load
from policy import BOT, HUMAN, WRONG, bot_answers, cheapest, score


def top(model_classes, proba):
    return proba.max(1), model_classes[proba.argmax(1)]


def main():
    train, test = load("train"), load("test")
    seen = set(train.text.str.lower().str.strip())
    repeats = test.text.str.lower().str.strip().isin(seen)
    test = test[~repeats].reset_index(drop=True)
    print(f"train {len(train)}, test {len(test)} ({repeats.sum()} repeats of training questions removed)")

    # pick the rule on training data only
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = cross_val_predict(build(), train.text, train.category, cv=folds, method="predict_proba", n_jobs=2)
    names = np.unique(train.category)
    conf, pred = top(names, oof)
    choice = cheapest(conf, pred, train.category)
    t = choice["threshold"]

    # then look at the test set once
    model = build().fit(train.text, train.category)
    c, p = top(model.classes_, model.predict_proba(test.text))
    y = test.category.to_numpy()
    print(f"accuracy if the bot answers everything: {(p == y).mean():.3f}")
    res = pd.DataFrame([dict(rule=n, **score(c, p, y, x)) for n, x in
                        [("chosen", t)] + [(f"{v:.1f}", v) for v in (0, .3, .5, .7, .9)]])
    res.to_csv("results/thresholds.csv", index=False, float_format="%.4f")
    print(res.round(3).to_string(index=False))
    print(f"\npeople answer everything: ${HUMAN:.2f} per question")

    # does the choice hold if the guess about the cost of a wrong answer is off?
    sens = []
    for w in (5, 10, 25, 50, 100, 200):
        tt = cheapest(conf, pred, train.category, wrong=w)["threshold"]
        sens.append(dict(cost_of_wrong_answer=w, **{k: v for k, v in score(c, p, y, tt, wrong=w).items()
                    if k in ("threshold", "bot_share", "wrong_when_bot_answers", "cost_per_question")}))
    sens = pd.DataFrame(sens)
    sens.to_csv("results/sensitivity.csv", index=False, float_format="%.4f")
    print("\n" + sens.round(3).to_string(index=False))

    # where the bot is wrong after the rule
    a = bot_answers(c, p, t)
    d = pd.DataFrame({"text": test.text, "actual": y, "predicted": p, "confidence": c.round(3), "bot": a})
    d["wrong"] = d.bot & (d.actual != d.predicted)
    d[d.wrong].sort_values("confidence", ascending=False).drop(columns=["bot", "wrong"]) \
        .to_csv("results/bot_mistakes.csv", index=False)
    pairs = d[d.wrong].groupby(["actual", "predicted"]).size().sort_values(ascending=False)
    pairs.rename("count").reset_index().to_csv("results/confused_topics.csv", index=False)
    print(f"\nmistakes left: {d.wrong.sum()}; top pairs\n{pairs.head(6).to_string()}")
    by = d.groupby("actual").agg(asked=("bot", "size"), bot_share=("bot", "mean"), wrong=("wrong", "sum"))
    by.sort_values("bot_share").to_csv("results/by_topic.csv", float_format="%.3f")

    # questions that have nothing to do with this bank's 77 topics
    other = pd.DataFrame(json.load(open("data/clinc.json"))["oos_test"], columns=["text", "label"])
    oc, op = top(model.classes_, model.predict_proba(other.text))
    oa = bot_answers(oc, op, t)
    print(f"\nunrelated questions: {len(other)}, bot answers {oa.mean():.1%} at the chosen rule, "
          f"{bot_answers(oc, op, 0).mean():.1%} with no rule")
    other.assign(bot_would_say=op, confidence=oc.round(3))[oa].sort_values("confidence", ascending=False) \
        .drop(columns="label").to_csv("results/unrelated_answered.csv", index=False)

    grid = np.round(np.arange(0, 1, .02), 2)
    g = pd.DataFrame([score(c, p, y, x) for x in grid])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(g.bot_share * 100, g.wrong_when_bot_answers * 100, color="#0f766e", lw=2)
    k = score(c, p, y, t)
    ax[0].plot(k["bot_share"] * 100, k["wrong_when_bot_answers"] * 100, "o", color="#b45309", ms=8)
    ax[0].annotate("chosen rule", (k["bot_share"] * 100, k["wrong_when_bot_answers"] * 100),
                   xytext=(-78, 14), textcoords="offset points", color="#b45309")
    ax[0].set(title="The more the bot answers, the more it gets wrong",
              xlabel="Questions the bot answers (%)", ylabel="Of those, wrong (%)", ylim=(0, None))
    ax[1].plot(g.threshold, g.cost_per_question, color="#0f766e", lw=2)
    ax[1].axhline(HUMAN, color="#6b7280", ls="--", lw=1)
    ax[1].text(.02, HUMAN + .12, "people answer everything", color="#6b7280")
    ax[1].axvline(t, color="#b45309", lw=1)
    ax[1].set(title=f"Cost per question (a wrong answer costs ${WRONG:.0f})",
              xlabel="How sure the bot must be before it answers", ylabel="Dollars", ylim=(0, HUMAN + .8))
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/charts.png", dpi=150)


if __name__ == "__main__":
    main()
