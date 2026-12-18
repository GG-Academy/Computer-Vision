# Module 10: NLP in Aviation — North Pole Ops Activity

A lightweight, festive Python activity for *AI Applied in Aviation* (Module 10). Students run a TF-IDF + Random Forest text classifier on a holiday-themed aviation dataset, test domain shift on unexpected logs, and make small tweaks as a participation check.

## File Structure

- `sleigh_domain_shift.py` — Main script containing the mini-dataset, TF-IDF vectorization, Random Forest evaluation, and surprise domain-shift predictions.
- `README.md` — Student instructions and attendance/participation tweaks.

## Setup & Run

```bash
pip install pandas scikit-learn
python sleigh_domain_shift.py
```

## Participation Tweaks

1. Preprocessing check: Toggle `lowercase=False` (or add `stop_words="english"`) in TfidfVectorizer and note whether confidence changes on MEL or FL400.
2. Dataset expansion: Add 2 custom rows (`north_pole`, `de_icing`, `traffic`, or `weather`) and re-run.
3. One-line takeaway: Submit which surprise log fooled the model most and why (via LMS).
