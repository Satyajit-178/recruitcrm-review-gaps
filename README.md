# Recruit CRM review gap analysis

A product gap analysis of all **483 public Capterra reviews of Recruit CRM** (June 2019 to November 2026). It sorts every complaint into product themes, tracks how they changed over time, and turns the result into three product ideas.

**Report:** https://satyajit-178.github.io/recruitcrm-review-gaps/

## Key findings

- Recruit CRM is rated **4.88 / 5**, and 90% of reviews are 5 stars. Reviewers praise ease of use and customer support most.
- Even so, the share of reviews that name a real problem grew from **57% (2019–21) to 64% (2022–23) to 75% (2024–26)**. Likelihood to recommend fell from 9.76 to 9.40.
- Complaints are spread out: no theme is above 14%. The largest are interface and navigation, speed and reliability, customisation limits, and integrations.
- **Six themes are growing** as a share of complaints: customisation (8% → 17%), reporting (6% → 12%), learning curve (5% → 12%), search (8% → 12%), pricing and plan limits (8% → 13%), and AI features (0% → 6%).
- Value for money is the lowest sub-rating in 2024–26 (4.69 / 5).
- 41 of the 134 reviewers who named their previous tool came from **Bullhorn**, more than the next nine products put together.

## Three product ideas

| Rank | Problem | Build | Measure |
|---|---|---|---|
| 1 | Reporting complaints doubled; 23% of those reviewers gave under 5 stars, against 10% overall | A report builder with saved templates for owners, recruiters and client updates | Accounts that save a custom report within 30 days |
| 2 | Search complaints rising: radius search, title + location filters, hiding already-screened people, matching to a job description | Location-aware search, "hide already reviewed", "find matches for this job" | Searches that end in a shortlist |
| 3 | Customisation and pricing complaints rising, often about limits tied to a plan | Small paid add-ons (custom fields, API) and smaller credit packs | Add-on take-up, value-for-money rating |

## Method

1. **Data.** The 483 reviews on Recruit CRM's public Capterra page, collected on 13 Dec 2026: ratings, the "like" and "dislike" answers, tenure, and products switched from. Reviewer names were not collected.
2. **Real complaints.** A keyword rule removes "nothing to dislike" answers. All 479 dislike answers were then read and the rule corrected by hand; every correction is listed in `data/manual_labels.json`. That leaves 311 real complaints.
3. **Themes.** 19 keyword rules (in `analyze.py`), written after reading the complaints, then checked match by match in context. 13 complaints fit no theme.
4. **Sentiment model.** TF-IDF (1–2 word n-grams) + logistic regression, trained on reviewers' own like (positive) and dislike (negative) answers. The data is split by review, so no reviewer appears in both training and test sets.

| Held-out answers | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 240 | 90% | 0.902 | 0.896 | 0.895 |

The model learned "easy to use" and "support" as positive and "slow", "missing" and "wish" as negative. It labels most "nothing to dislike" answers as negative, though, because they sit under the dislike question. It agreed with the hand labels on only 65% of answers, so the hand labels decide what counts as a complaint. The model's score is kept as a measure of how negative each complaint reads.

## Limitations

- 90% of reviews are 5 stars and 70% of reviewers had used the product for under a year.
- 2024–26 has 137 reviews, so small shifts in share are rough.
- Capterra reviews are written by people who chose to review, and 8 of the 483 mention an incentive. They are not a random sample of customers.

## How this was built

I chose the question and the data source and collected the reviews. I used [Claude Code](https://claude.com/claude-code), an AI coding assistant, to write the analysis code and the report page, and to make the first pass at labelling complaints and writing the theme rules. Everything needed to check the numbers is here: the code, the hand-corrected labels and a per-review results file.

## Run it

```
pip install -r requirements.txt
python analyze.py
```

`analyze.py` reads `data/reviews_raw.json` and writes `docs/summary.json` (the report's data) and `data/review_labels.csv` (one row per review: ratings, theme flags and model score, no text).

**Review text is not in this repository.** It belongs to the reviewers and Capterra, so `data/reviews_raw.json` is kept out of git. To rerun the analysis, save the reviews from the [Capterra page](https://www.capterra.com/p/174348/Recruit-CRM/reviews/) in the same shape.

## Files

| Path | What it is |
|---|---|
| `analyze.py` | The whole analysis: model, complaint labels, themes, trends |
| `data/manual_labels.json` | Review ids whose complaint label was corrected by hand |
| `data/review_labels.csv` | Per-review ratings, theme flags and model score (no review text) |
| `docs/index.html` | The report page (GitHub Pages) |
| `docs/summary.json` | Aggregated results the report page reads |

An independent student project, not affiliated with Recruit CRM.
