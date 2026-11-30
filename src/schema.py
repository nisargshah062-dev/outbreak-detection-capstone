"""
schema.py

The canonical record format every raw post/article flows through, from
ingestion to publishing. Keeping this in one place means every module
(collectors, storage, noise filter, validation, publishing) agrees on
column names.

RAW_COLUMNS -- what a collector produces, one row per post/article:
    post             : the raw text (post, tweet, caption, headline)
    date             : YYYY-MM-DD
    location         : city/location name
    disease_keyword  : the keyword that caused this post to be ingested
                        (collectors query by keyword, e.g. "fever", "cough" --
                        this is NOT a claim the post is a real symptom report,
                        just which keyword matched. That judgment call is what
                        the noise filter step exists to make.)
    source           : "reddit" | "twitter" | "instagram" | "news" | etc.

After cleaning, two columns are added on top of RAW_COLUMNS (see
noise_filter.py's NoiseFilter.clean_dataframe):
    is_relevant      : 1 if the noise filter judged this a genuine symptom
                        report, 0 if figurative/sarcastic/off-topic noise
    relevance_score  : the classifier's confidence, 0-1
"""

# Shared by generate_synthetic_data.py and real_data_collector.py so their
# date windows can never drift apart -- they used to each hardcode their own
# 364/365-day constant independently, which happened to agree only by
# coincidence. 1095 = 3 years: more outbreak events for tighter confidence
# intervals (13 events/year was the single most repeated caveat in this
# project's README), and more real historical data from the sources that
# actually support date-ranged queries (GDELT, WHO FluNet) -- see README's
# "Extending the data window" section for which real sources this does and
# doesn't help.
WINDOW_DAYS = 1095

RAW_COLUMNS = ["post", "date", "location", "disease_keyword", "source"]

DISEASE_KEYWORDS = [
    "fever", "cough", "sore throat", "fatigue", "body ache", "chills",
    "nausea", "diarrhea", "headache", "shortness of breath", "vomiting",
    "rash", "loss of appetite", "muscle pain",
]

DISEASE_GROUPS = {
    "influenza": ["fever", "cough", "sore throat", "fatigue", "chills", "shortness of breath", "headache"],
    "dengue": ["fever", "body ache", "nausea", "vomiting", "rash", "loss of appetite", "muscle pain", "headache"],
}

# Keywords that commonly show up in figurative/idiomatic speech and therefore
# need the most scrutiny from the noise filter.
# A tuple, not a set: generate_synthetic_data.py does RNG.choice(list(...)) on this,
# and a set's iteration order is randomized per-process by PYTHONHASHSEED -- that
# silently desynced the seeded RNG(42) stream on every fresh run (inject_typos()
# consumes a different number of draws depending on which keyword gets picked),
# making the "reproducible" synthetic dataset actually different every run.
FIGURATIVE_PRONE_KEYWORDS = ("fever", "headache", "chills", "pain", "sick")

