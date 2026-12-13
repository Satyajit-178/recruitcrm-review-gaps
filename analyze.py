"""Find product gaps in Recruit CRM's public Capterra reviews.

Input : data/reviews_raw.json  (483 reviews read from Capterra's public review pages;
        kept local and not committed, because review text belongs to its authors)
Output: docs/summary.json      (aggregates used by the report page)
        data/review_labels.csv (one row per review: ratings, theme flags, model score; no text)

Steps
1. Train a TF-IDF + Logistic Regression sentiment model on the reviews' own
   "What do you like" (positive) and "What do you dislike" (negative) answers,
   split by review so no reviewer appears in both train and test.
2. Use the model to separate real complaints from "nothing to dislike" answers.
3. Tag each complaint with product themes (keyword rules written after reading
   every complaint) and rank themes by how often they come up.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

RAW = Path("data/reviews_raw.json")
THEMES = {
    "Search and matching": r"search|filter|boolean|radius|zip ?code|geocod|geograph|by (title|location)|recherche|match cv|match .{0,20}\bjd\b|sort(ing)? (of )?applicants|exclude members",
    "Reporting and dashboards": r"report(?!/)|dashboard|kpi|analytics|data ?visuali|statistic|metrics|indicadores",
    "Speed and reliability": r"\bslow(?!ly)|\blag(s|ging)?\b|freez|loading|\bloads\b|to load|load speed|bug|glitch|crash|refresh|logged me out|signs me out|doesn'?t (save|load)|not (always )?functioning|doesn'?t work|show(s)? error|(bit|little) faster|speed (of|was)|^price, search feauture, speed|delay (when|between)",
    "Customization limits": r"customi[sz](e|ation|able|ing)(?! video)|flexib|rigid|adjustable|personali[sz]|custom field|tailored to|preset|remove those features|fixed features|pipelines are mandatory|pipeline steps",
    "Pricing, plans and contract": r"price|pricey|expensive|cost|credit|tier|higher.{0,15}plan|team plan|pro plans|enterprise (package|plan)|license|cheaper|\$\d|subscription|lite version|data out",
    "Learning curve and onboarding": r"learning curve|\blearn(?!ing to use)|training|user guide|documented|getting used|get used|hard to use|tricky|overwhelming|master|not very technical|tech savvy|keep (on top|up)|difficult to use|initial setup|setup can be|set it up|transition|transferring data|onerous|communicat(ed|ing)",
    "Interface, views and navigation": r"\bui\b|\bux\b|interface|layout|navigation|not (very |so )?intuitiv|no es tan intuitivo|intuitive for|clunky|look and feel|visual design|visual sales|datavisual|busy|clicks|boxes to click|\bgui\b|dull|responsive design|not very responsive|kanban|\bviews?\b|display|fields? could|visibility|overview page|only works on chrome|login home page|2 ways|notes section|fonts",
    "Duplicates and data quality": r"duplicates|duplicate (candidate|profile|section)|duplicating|de-?dup|merge|data enrichment|not exported|\bimport(ing)?\b|tidy|dissapears|lose all|not (always )?100% accurate",
    "Resume parsing and CV formatting": r"pars(e|ing|er)|cv format|resume format|cv template|resume builder|cv builder|cv mapping|word recognition|formatting|landscape format",
    "Email, calendar and messaging": r"e-?mail|outlook|mailbox|inbox|calendar|nylas|calendly|signature|spell|messag|\bmails\b",
    "Integrations, API and extension": r"integrat|\bapi\b|zapier|plugin|ms teams|seekout|power ?bi|ecosystem|open-source|payroll|chrome extension|extension (does|on)|linkedin|widget|xing",
    "Job posting and careers page": r"career|job page|job board|jobboard|job post|posting|publish|apec|employer interface",
    "AI features": r"(?<!['’])\bai\b|data enrichment|resume generator",
    "Languages and localisation": r"language|translat|german|french|dutch|danish|japanese|spanish|english only|in english",
    "Texting, calling and mobile": r"\bsms\b|text candidates|texting|calling|mobile app|android app|native app|on my phone",
    "Sales and business development": r"\bdeals?\b|sales|business development|crm part|core crm|marketing|options about crm",
    "Bulk actions, tasks and automation": r"bulk|select all|one by one|automation|automated|automatic email|automatically (send|change)|change automatically|automatique|automatisch|at once|plus de 50|tasks can|task management|manually|duplication of work|future date",
    "Missing workflow features": r"missing|not finished|\black\b|edge case|offer letter|interview(ing)? (tools|templates)|\beeo\b|freelance|temps|assessment|prescreening|internal recruiter|features are needed|features we would like|more features|wait for some features|not supported|chatbot",
    "Support and roadmap pace": r"support lagged|customer service is slow|\breps\b|promised|implemented the way|releases|delayed|voting|takes long|updates that|extra push",
}
NO_COMPLAINT = re.compile(
    r"^\W*(nothing|none|no(ne)?\s*(real )?(cons|complaints?|dislikes?|issues|negatives)|n/?a\b|nil\b|na\b|"
    r"i (can'?t|cannot|don'?t|do not|have not|haven'?t) (think|say|see|find|have|really)|there (is|are|isn'?t) (nothing|no|not)|"
    r"so far|honestly|actually|overall|everything|it'?s perfect|i struggle|i genuinely|i have (no|enjoyed|not found)|"
    r"have(n'?t)? not found|not (many|very much|sure)|we are happy|can'?t (think|wish|say|tell))", re.I)


def period(d):
    if not d:
        return "Date not shown"
    y = int(d[:4])
    return "2019-2021" if y <= 2021 else ("2022-2023" if y <= 2023 else "2024-2026")


def main():
    R = json.loads(RAW.read_text(encoding="utf-8"))
    df = pd.DataFrame(R)
    df["cons"] = df.cons.fillna("")
    df["year"] = df.date_iso.str[:4]
    df["period"] = df.date_iso.map(period)
    for k in ["Ease of Use", "Customer Service", "Features", "Value for Money", "Recommend (0-10)"]:
        df[k] = df.ratings.map(lambda r: r.get(k, np.nan))

    # 1. Sentiment model: pros = positive, cons = negative, grouped by review
    rows = [(r.id, r.pros, 1) for r in df.itertuples() if r.pros] + [(r.id, r.cons, 0) for r in df.itertuples() if r.cons]
    X = pd.DataFrame(rows, columns=["id", "text", "label"])
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, groups=X.id))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(X.text.iloc[tr]), X.label.iloc[tr])
    pred = clf.predict(vec.transform(X.text.iloc[te]))
    y = X.label.iloc[te]
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro")
    model = {"train_texts": len(tr), "test_texts": len(te), "accuracy": round(accuracy_score(y, pred), 3),
             "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
             "confusion_matrix": confusion_matrix(y, pred).tolist()}
    # refit on everything, then score each "dislike" answer
    clf.fit(vec.fit_transform(X.text), X.label)
    df["cons_neg_prob"] = [clf.predict_proba(vec.transform([c]))[0, 0] if c else 0.0 for c in df.cons]
    words = np.array(vec.get_feature_names_out())
    coef = clf.coef_[0]
    model["top_negative_terms"] = words[np.argsort(coef)[:15]].tolist()
    model["top_positive_terms"] = words[np.argsort(coef)[-15:]][::-1].tolist()

    # 2. Real complaint: the model reads the answer as negative and it is not a "nothing to dislike" answer
    manual = json.loads(Path("data/manual_labels.json").read_text(encoding="utf-8"))
    rule_none = df.cons.map(lambda c: (not c) or bool(NO_COMPLAINT.search(c)) and len(c) < 120)
    df["complaint"] = (~rule_none | df.id.isin(manual["complaint"])) & ~df.id.isin(manual["no_complaint"])
    # how well the model alone separates real complaints from "nothing to dislike" answers
    has = df.cons != ""
    model["complaint_detection_agreement"] = round(float(((df.cons_neg_prob >= 0.5) == df.complaint)[has].mean()), 3)

    # 3. Themes
    flags = {t: df.complaint & df.cons.str.contains(pat, case=False, regex=True) for t, pat in THEMES.items()}
    df = pd.concat([df, pd.DataFrame(flags)], axis=1)
    C = df[df.complaint]
    themes = []
    for t in THEMES:
        sub = C[C[t]]
        themes.append({
            "theme": t, "mentions": int(len(sub)),
            "share_of_complaints": round(len(sub) / len(C), 3),
            "avg_rating": round(float(sub.overall.mean()), 2) if len(sub) else None,
            "share_below_5": round(float((sub.overall < 5).mean()), 3) if len(sub) else None,
            "avg_negativity": round(float(sub.cons_neg_prob.mean()), 3) if len(sub) else None,
            "by_period": {p_: round(float(sub.period.eq(p_).sum() / max(C.period.eq(p_).sum(), 1)), 3)
                          for p_ in ["2019-2021", "2022-2023", "2024-2026"]},
        })
    themes.sort(key=lambda d: -d["mentions"])

    switched = Counter(s for l in df.switched_from for s in l)
    alts = Counter(s for l in df.alternatives for s in l)
    sub_ratings = {k: round(float(df[k].mean()), 2) for k in ["Ease of Use", "Customer Service", "Features", "Value for Money"]}
    summary = {
        "source": "Capterra public reviews of Recruit CRM, read 13 Dec 2026",
        "reviews": int(len(df)),
        "date_range": [df.date_iso[df.date_iso != ""].min(), df.date_iso.max()],
        "avg_overall": round(float(df.overall.mean()), 2),
        "rating_counts": {str(k): int(v) for k, v in df.overall.round().value_counts().sort_index().items() if not np.isnan(k)},
        "sub_ratings": sub_ratings,
        "avg_recommend": round(float(df["Recommend (0-10)"].mean()), 2),
        "reviews_by_period": df.period.value_counts().sort_index().to_dict(),
        "complaints": int(len(C)),
        "complaints_by_period": C.period.value_counts().sort_index().to_dict(),
        "no_complaint": int((~df.complaint).sum()),
        "periods": {p_: {"reviews": int(len(g)), "complaint_share": round(float(g.complaint.mean()), 3),
                         "overall": round(float(g.overall.mean()), 2),
                         "value_for_money": round(float(g["Value for Money"].mean()), 2),
                         "recommend": round(float(g["Recommend (0-10)"].mean()), 2)}
                    for p_, g in df.groupby("period") if p_ != "Date not shown"},
        "untagged_complaints": int((C[list(THEMES)].sum(axis=1) == 0).sum()),
        "themes": themes,
        "switched_from": switched.most_common(10),
        "alternatives_considered": alts.most_common(10),
        "tenure": df.tenure.replace("", "Not given").value_counts().to_dict(),
        "model": model,
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keep = ["id", "date_iso", "overall", "Ease of Use", "Customer Service", "Features", "Value for Money",
            "Recommend (0-10)", "tenure", "cons_neg_prob", "complaint"] + list(THEMES)
    df[keep].to_csv("data/review_labels.csv", index=False)

    print(json.dumps({k: summary[k] for k in ["reviews", "date_range", "avg_overall", "rating_counts", "sub_ratings",
                                              "avg_recommend", "reviews_by_period", "complaints", "complaints_by_period", "no_complaint"]}, indent=1))
    print(json.dumps(model, indent=1))
    for t in themes:
        print(f'{t["theme"]:34} {t["mentions"]:3}  {t["share_of_complaints"]:.0%}  avg {t["avg_rating"]}  <5: {t["share_below_5"]}  {t["by_period"]}')
    print("switched from", summary["switched_from"])
    print("alternatives", summary["alternatives_considered"])
    print("untagged complaints:", int((C[list(THEMES)].sum(axis=1) == 0).sum()))


if __name__ == "__main__":
    main()
