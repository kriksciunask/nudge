"""Visit words -> one short English text, so a pretrained language model (RoBERTa) can read a visit.

Our own models read the click words as ids. A pretrained model only knows English, so each word is written
out in plain words it has seen in pre-training ("expensive", "again", "returning"):

    ["returning", "visits_2_4", "view_expensive_start", "view_expensive_again_long", "cart_expensive_again_quick"]
    -> "Returning shopper. 2 to 4 visits in the last two weeks. Viewed expensive product. Viewed expensive
        product again after a long pause. Added expensive product to cart again quickly."

Same information as the words, nothing added. Long visits keep the shopper words and the LAST `MAX_CLICKS` clicks
(our Transformer also reads only the last 64 words, nudge/contract.py BLOCK_SIZE).
"""

MAX_CLICKS = 30   # keeps almost every text under 256 RoBERTa tokens; p99 of visits is 45 words

SHOPPER = {
    "new": "New shopper.",
    "returning": "Returning shopper.",
    "bought_recently": "Bought something in the last two weeks.",
    "visits_1": "1 visit in the last two weeks.",
    "visits_2_4": "2 to 4 visits in the last two weeks.",
    "visits_5plus": "5 or more visits in the last two weeks.",
    "last_today": "Last visit today.",
    "last_1_3d": "Last visit 1 to 3 days ago.",
    "last_4_14d": "Last visit 4 to 14 days ago.",
}
ACTION = {"view": "Viewed", "cart": "Added"}
PRICE = {"cheap": "cheap", "mid": "mid-priced", "expensive": "expensive"}
GAP = {"start": "", "quick": " quickly", "normal": " after a short pause", "long": " after a long pause",
       "away": " after being away"}


def click_sentence(word: str) -> str:
    """'cart_expensive_again_quick' -> 'Added expensive product to cart again quickly.'"""
    parts = word.split("_")
    event, band, gap = parts[0], parts[1], parts[-1]
    again = " again" if "again" in parts else ""
    if event == "view":
        return f"Viewed {PRICE[band]} product{again}{GAP[gap]}."
    return f"Added {PRICE[band]} product to cart{again}{GAP[gap]}."


def visit_text(words: list[str]) -> str:
    shopper = [SHOPPER[w] for w in words if w in SHOPPER]
    clicks = [w for w in words if w not in SHOPPER]
    dropped = len(clicks) - MAX_CLICKS
    clicks = clicks[-MAX_CLICKS:]
    middle = [f"{dropped} earlier clicks."] if dropped > 0 else []
    return " ".join(shopper + middle + [click_sentence(w) for w in clicks])
