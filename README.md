# handoff

When should a support bot answer a customer, and when should it pass the question to a person?

I tested this on 3,074 real banking questions the bot had not seen.

![charts](results/charts.png)

## What I found

| | Bot answers everything | With the handover rule |
|---|---|---|
| Questions the bot answers | 100% | 80% |
| Of those, wrong | 8.4% | 3.0% |
| Unrelated questions it answers anyway | 100% | 3.1% |

- The rule has two parts. The bot must be at least 60% sure, and six urgent topics (lost cards, payments the customer doesn't recognise) always go to a person.
- If a person costs $6 a question and a wrong answer costs $25, that is about $2.20 a question. These prices are my guesses. `results/sensitivity.csv` shows how the rule moves when they change.
- The more a mistake costs, the less the bot should answer: at $200 a mistake, its share falls to 53%.

The one-page version for a support manager is in [memo.md](memo.md).

## How it works

`model.py` sorts a question into one of 77 topics with TF-IDF and logistic regression. `policy.py` decides who answers. `run.py` picks the rule using only the training questions, then looks at the test questions once.

I kept the model simple because the question here is the handover rule, not the model. The rule works with any model that gives a confidence.

## What it doesn't show

- "Wrong" means the wrong topic. A bot can pick the right topic and still give a bad answer.
- Some mistakes are the dataset's. "whats your exchange rate" is labelled as a question about exchange *charges*.
- Confidence can be badly off: the bot was 93% sure that "can a polar bear live in alabama" was about supported countries.
- One lost-card question out of 40 still got past the rule, because the bot took it for another topic.

## Run it

```
pip install -r requirements.txt
sh get_data.sh
python run.py
python -m pytest
```

## Data

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (CC BY 4.0) and the out-of-scope questions from [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0).
