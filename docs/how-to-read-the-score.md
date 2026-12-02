# How to read Nudge's % (purchase intent)

Plain-words answers to the questions people ask about the live % in the demo. Numbers checked 2 Dec on the final
Transformer (3 seeds averaged, `results/tuned/transformer_4eb04ce3_s{42,43,44}_*.npy`).

## What the % means

It is **not** "the chance they buy right now". Every scored visit ended without a purchase. The % says:

> Out of 100 shoppers who leave after clicking like this, about N come back and buy within 7 days, with no message.

The demo now says exactly that, plus a comparison with the average shopper (8.7% of all scored visits come back,
so "9 in 100").

## Is the % honest? (calibration)

Yes. Grouping the 293,402 test visits by score and checking what really happened:

| Model said | Mean score | Really came back | Share of visits |
| --- | --- | --- | --- |
| under 3% | 1.9% | 2.0% | 21% |
| 3–5.5% | 4.1% | 4.1% | 20% |
| 5.5–8% | 6.7% | 6.7% | 16% |
| 8–12% | 9.8% | 9.9% | 17% |
| 12–20% | 15.6% | 15.3% | 17% |
| 20–30% | 22.8% | 23.5% | 7% |
| 30–40% | 33.6% | 37.0% | 0.8% |
| 40–50% | 43.8% | 53.7% | 0.2% |
| over 50% | 53.6% | 59.4% | 160 visits |

Validation looks the same. At the very top the model is slightly too cautious (says 44%, really 54%).
Course link: this is why we can read the sigmoid output as a probability (binary cross-entropy training).

## "Why predict coming back, not the overall chance to buy?"

1. Nudge acts only when a shopper **leaves without buying**. Their chance of buying in this visit is already 0, so
   "will they buy?" and "will they come back and buy?" are the same question at that moment. An earlier version
   predicted "buys in this visit" (`build_sessions`) and was dropped: by the time a message goes out, the visit is over.
2. "They come back anyway" is exactly what Nudge looks for. A high score means **keep your discount** (it would be
   wasted), a very low score means just browsing (stay quiet), and the middle is where a discount can change something.
3. 7 days: the question needs a time limit, and abandoned-cart flows work within hours to days. The label is
   "buys anything", not "buys the same product" (only about half buy from the cart they left).
4. What a shop really wants is the **difference** a discount makes: chance with the discount minus chance without it.
   Nudge predicts the "without" part; the "with" part needs an A/B test.

One line for the pitch: "When a shopper leaves, Nudge asks: will they come back and buy on their own? If yes, keep
your discount. If they're undecided, that's where a discount can actually change something."

## Can it reach 100%?

No. The highest test score is 57%. Two reasons:

1. These shoppers **just left without buying**. Only 8.7% of them come back (21% of cart abandoners), so a score near
   100% would mean "certain to come back", which almost never happens.
2. Clicks carry limited information. Two shoppers can click the same way and only one comes back. That is why AUC
   stops around 0.73.

## "At what % do people buy?"

There is no switch point. It is a rate: at 20%, 20 of 100 such shoppers come back. Useful reference points:
average shopper 8.7%, average cart abandoner 21%, top 10% of scores about 25%.

## Where should Nudge step in? (the cut-offs)

A discount is worth giving when the extra buyers it wins earn more than the discount handed to people who would buy
anyway. Example (assumed: €50 cart, 30% margin = €15 profit, 10% discount = €5), per 100 shoppers who get the discount:

| Score | Discount wasted on people who'd buy anyway | Extra buyers needed to pay that back | Verdict |
| --- | --- | --- | --- |
| 5% | 5 × €5 = €25 | 3 of the 95 others | Cheap to try, but these are mostly browsers who rarely respond, and a message annoys them → **no message** |
| 20% | 20 × €5 = €100 | 10 of the 80 others (12%) | Plausible for undecided shoppers → **reminder + 10%** |
| 40% | 40 × €5 = €200 | 20 of the 60 others (33%) | Unrealistic → **reminder only** |

(€100 ÷ (€15 − €5) = 10 extra buyers.)

What the demo uses (`nudge/decision.py`, chosen on validation data only):

| Slider | No message below | Reminder + 10% between | Reminder only above |
| --- | --- | --- | --- |
| Stingy | 8% | 8–17.5% | 17.5% |
| Middle (the setting we report) | 5.5% | 5.5–21.5% | 21.5% |
| Generous | 3% | 3–26.6% | 26.6% |

The upper line is a percentile of cart abandoners' validation scores (middle = discount the 60% with the lowest scores).
That gives −43% wasted discount money vs "discount everyone", at the cost of 7,359 vs 4,080 cart abandoners left
without a nudge who did not come back.

## The honest limit (say it before they ask)

The model predicts who comes back on their own. Whether the 10% actually converts the middle group (the "12%" in the
table) is not in this data: no messages were sent. Only an A/B test can measure it (some shoppers randomly get the
discount, some don't). That is the next step we propose to Hostinger.
