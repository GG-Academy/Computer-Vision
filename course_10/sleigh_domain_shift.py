import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Festive aviation mini-dataset
data = [
    ("FL350 heavy snow de-icing fluid Type IV applied before pushback", "de_icing"),
    ("Rime ice on wing leading edge during descent, hold required", "de_icing"),
    ("Anti-ice valve check completed at gate, no anomalies", "de_icing"),
    ("Holiday peak arrival congestion, holding pattern over VOR", "traffic"),
    ("Slot delay 45 min due to Christmas charter wave at hub", "traffic"),
    ("Ramp crowded with baggage carts, pushback clearance pending", "traffic"),
    ("NOTAM runway braking action poor due to compacted snow", "weather"),
    ("Crosswind gusts 32 kt with blowing snow on final approach", "weather"),
    ("Low visibility CAT II approach, freezing fog reported", "weather"),
    ("Santa sleigh AUX heater warm, elf cargo straps verified", "north_pole"),
    ("Lead reindeer visor fogged in blizzard, lantern check OK", "north_pole"),
    ("Toy pallet manifest balanced, cookie thermos secured", "north_pole"),
]

df = pd.DataFrame(data, columns=["text", "label"])

# TF-IDF vectorization (try lowercase=False to preserve codes like MEL or FL350)
vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=1/3, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

print("= Test Set Evaluation =")
preds = clf.predict(X_test)
print(classification_report(y_test, preds, zero_division=0))

# Domain shift test on surprise holiday messages
surprise_logs = [
    "MEL item open: sleigh bell chime intermittent above FL400",
    "De-icing bay full, tinsel debris spotted near taxiway Bravo",
    "Urgent gift reroute due to aurora borealis geomagnetic alert",
]

X_surprise = vectorizer.transform(surprise_logs)
surprise_preds = clf.predict(X_surprise)
probs = clf.predict_proba(X_surprise).max(axis=1)

print("= Surprise Holiday Log Predictions =")
for log, pred, conf in zip(surprise_logs, surprise_preds, probs):
    print(f"[{pred} | conf={conf:.2f}] {log}")
