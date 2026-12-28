import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from policy import bot_answers, cheapest, score

CONF = [.9, .9, .4, .95]
PRED = ["exchange_rate", "card_arrival", "card_arrival", "lost_or_stolen_card"]
REAL = ["exchange_rate", "exchange_rate", "card_arrival", "lost_or_stolen_card"]


def test_urgent_topics_never_go_to_the_bot():
    assert list(bot_answers(CONF, PRED, .5)) == [True, True, False, False]


def test_score_counts_and_cost():
    r = score(CONF, PRED, REAL, .5, human=6, bot=0, wrong=20)
    assert r["bot_share"] == .5 and r["wrong_when_bot_answers"] == .5
    assert r["cost_per_question"] == (6 * 2 + 26) / 4  # two to people, one mistake


def test_costly_mistakes_raise_the_bar():
    low = cheapest(CONF, PRED, REAL, wrong=0)["threshold"]
    conf = [.9, .6, .4, .95]
    high = cheapest(conf, PRED, REAL, wrong=500)["threshold"]
    assert high > .6 >= low
