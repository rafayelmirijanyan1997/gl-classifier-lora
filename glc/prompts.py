"""The prompt every LLM approach uses."""

from glc.accounts import ACCOUNT_NAMES

SYSTEM_PROMPT = (
    "You classify bank-transaction descriptions into a ledger account. "
    "Reply with exactly one account name from this list and nothing else:\n"
    + "\n".join(f"- {name}" for name in ACCOUNT_NAMES)
)


def pick_shots(train, n=5, seed=0):
    """n training rows from n different accounts."""
    # TODO: one row per account (train.groupby("account").sample(1, random_state=seed)),
    #       then .sample(n, random_state=seed) of those. Return description + account.
    return train.groupby("account").sample(1, random_state=seed).sample(n, random_state=seed)[["description", "account"]]


def build_messages(description, shots=None):
    """Chat messages: system, then (user, assistant) per shot, then the real user message."""
    # TODO: start with [{"role": "system", "content": SYSTEM_PROMPT}]
    #       for each shot: append a user message (description) and an assistant message (account)
    #       finally append the user message with `description`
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
    # TODO: strip whitespace, quotes and a trailing "." then look up text.lower() in _LOOKUP
    text = text.strip().strip('"').strip("'")
    if text.endswith("."):
        text = text[:-1]
    return _LOOKUP.get(text.lower())