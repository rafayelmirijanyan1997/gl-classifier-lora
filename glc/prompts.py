"""The prompt every LLM approach uses."""

from glc.accounts import ACCOUNT_NAMES

SYSTEM_PROMPT = (
    "You classify bank-transaction descriptions into a ledger account. "
    "Reply with exactly one account name from this list and nothing else:\n"
    + "\n".join(f"- {name}" for name in ACCOUNT_NAMES)
)


def pick_shots(train, n=5, seed=0):
    """n training rows from n different accounts."""

    return train.groupby("account").sample(1, random_state=seed).sample(n, random_state=seed)[["description", "account"]]


def build_messages(description, shots=None):
    """Chat messages: system, then (user, assistant) per shot, then the real user message."""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if shots is not None:
        for _, shot in shots.iterrows():
            messages.append({"role": "user", "content": shot["description"]})
            messages.append({"role": "assistant", "content": shot["account"]})
    messages.append({"role": "user", "content": description})
    return messages


_LOOKUP = {name.lower(): name for name in ACCOUNT_NAMES}


def parse_answer(text):
    """Return the account name, or None if the reply isn't one of the 20."""

    text = text.strip().strip('"').strip("'")
    if text.endswith("."):
        text = text[:-1]
    return _LOOKUP.get(text.lower())


def training_messages(description, account):
    """The same chat the model sees at prediction time, plus the correct answer."""

    messages = build_messages(description)
    messages.append({"role": "assistant", "content": account})
    return messages