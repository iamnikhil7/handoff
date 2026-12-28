"""When does the bot answer, and what does that cost?"""
import numpy as np

# A wrong answer here can lose the customer money, so a person always takes these.
ALWAYS_HUMAN = {
    "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "card_payment_not_recognised", "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
}

# Dollars per question. These are assumptions, not data: change them for a real team.
HUMAN, BOT, WRONG = 6.00, 0.25, 25.00


def bot_answers(confidence, predicted, threshold):
    allowed = ~np.isin(predicted, list(ALWAYS_HUMAN))
    return (np.asarray(confidence) >= threshold) & allowed


def score(confidence, predicted, actual, threshold, human=HUMAN, bot=BOT, wrong=WRONG):
    predicted, actual = np.asarray(predicted), np.asarray(actual)
    a = bot_answers(confidence, predicted, threshold)
    bad = a & (predicted != actual)
    urgent = np.isin(actual, list(ALWAYS_HUMAN))
    n = len(actual)
    # the bot reads every question, so its cost is paid even when a person takes over
    cost = (bot * n + human * (~a).sum() + (wrong + human) * bad.sum()) / n
    return {"threshold": threshold, "bot_share": a.mean(),
            "wrong_when_bot_answers": bad.sum() / max(a.sum(), 1),
            "wrong_of_all": bad.mean(),
            "urgent_answered_by_bot": (a & urgent).sum(), "urgent_total": urgent.sum(),
            "cost_per_question": cost}


def cheapest(confidence, predicted, actual, grid=np.round(np.arange(0, 1.0, .01), 2), **costs):
    rows = [score(confidence, predicted, actual, t, **costs) for t in grid]
    return min(rows, key=lambda r: r["cost_per_question"])
