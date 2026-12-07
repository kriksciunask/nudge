from nudge.contract import VOCAB
from nudge.verbalize import MAX_CLICKS, click_sentence, visit_text


def test_every_word_has_a_sentence():
    for w in VOCAB[1:]:
        assert visit_text([w]).endswith(".")


def test_example():
    assert click_sentence("cart_expensive_again_quick") == "Added expensive product to cart again quickly."
    assert visit_text(["returning", "visits_2_4", "view_mid_start"]) == (
        "Returning shopper. 2 to 4 visits in the last two weeks. Viewed mid-priced product.")


def test_long_visit_keeps_shopper_words_and_last_clicks():
    words = ["new"] + ["view_cheap_quick"] * (MAX_CLICKS + 5) + ["cart_cheap_quick"]
    text = visit_text(words)
    assert text.startswith("New shopper. 6 earlier clicks.")
    assert text.endswith("Added cheap product to cart quickly.")
