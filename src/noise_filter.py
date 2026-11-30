"""
noise_filter.py  (upgraded: advanced NLP preprocessing)

NLP pipeline order for each raw post:
  1. Emoji / unicode stripping
  2. URL removal
  3. Typo correction  (common misspellings → canonical form)
  4. Hindi-English transliteration  (romanised Hindi → English equivalents)
  5. Stopword removal  (English + common Hindi romanised stopwords)
  6. Rule-based idiom blocklist
  7. TF-IDF or BERT embedding → Logistic Regression noise classifier
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ─────────────────────────────────────────────────────────────────────────────
# 1. Emoji / special-character stripping
# ─────────────────────────────────────────────────────────────────────────────
# Matches any character outside the printable ASCII + basic Latin range,
# including emoji (U+1F300–U+1FAFF), Devanagari, and other Unicode blocks.
_EMOJI_RE = re.compile(
    r"["
    "\U0001F300-\U0001F9FF"   # Misc symbols, emoticons, transport
    "\U0001FA00-\U0001FAFF"   # Chess, extended pictographs
    "\U00002600-\U000026FF"   # Misc symbols
    "\U00002700-\U000027BF"   # Dingbats
    "\U0000FE00-\U0000FE0F"   # Variation selectors
    "]+",
    flags=re.UNICODE,
)


def strip_emoji(text: str) -> str:
    return _EMOJI_RE.sub(" ", text)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Typo correction map
# ─────────────────────────────────────────────────────────────────────────────
TYPO_CORRECTIONS = {
    # Symptom misspellings (common in social media)
    "feever":    "fever",
    "feverr":    "fever",
    "fevera":    "fever",
    "fevr":      "fever",
    "coughh":    "cough",
    "couggh":    "cough",
    "cogh":      "cough",
    "cof":       "cough",
    "nauseous":  "nausea",
    "nauseaa":   "nausea",
    "nauseating":"nausea",
    "chils":     "chills",
    "chillss":   "chills",
    "chillsa":   "chills",
    "headeche":  "headache",
    "headach":   "headache",
    "hedache":   "headache",
    "headach":   "headache",
    "bodyache":  "body ache",
    "bodyy":     "body",
    "achee":     "ache",
    "vomitting": "vomiting",
    "vomitting": "vomiting",
    "diarhea":   "diarrhea",
    "diarea":    "diarrhea",
    "platlet":   "platelet",
    "platlets":  "platelets",
    "infuenza":  "influenza",
    "influneza": "influenza",
    "dengue":    "dengue",
    "dengu":     "dengue",
    "maleria":   "malaria",
    "malaraia":  "malaria",
    "symptons":  "symptoms",
    "symtpoms":  "symptoms",
    "symtoms":   "symptoms",
}


def correct_typos(text: str) -> str:
    tokens = text.split()
    corrected = [TYPO_CORRECTIONS.get(t, t) for t in tokens]
    return " ".join(corrected)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Hindi-English transliteration (romanised Hindi → English)
# ─────────────────────────────────────────────────────────────────────────────
HINDI_TO_ENGLISH_MAP = {
    "bohot":   "very",
    "bahut":   "very",
    "hai":     "is",
    "hu":      "am",
    "hoon":    "am",
    "aur":     "and",
    "bhi":     "also",
    "ho":      "happen",
    "raha":    "happening",
    "rahe":    "are",
    "gaya":    "gone",
    "gale":    "throat",
    "kharas":  "irritation",
    "dost":    "friend",
    "shadi":   "wedding",
    "chadha":  "risen",
    "sabpe":   "everyone",
    "bheed":   "crowd",
    "ke":      "of",
    "aaj":     "today",
    "jaunga":  "will go",
    "jaa":     "go",
    "paunga":  "will be able to",
    "wajah":   "reason",
    "dilli":   "delhi",
    "garmi":   "heat",
    "changa":  "fine",
    "bhai":    "brother",
    "yaar":    "friend",
    "aisi":    "such",
    "di":      "gave",
    "poora":   "whole",
    "pure":    "whole",
    "lag":     "feeling",
    "bacche":  "child",
    "bachhe":  "child",
    "ko":      "to",
    "din":     "day",
    "se":      "since",
    "mujhe":   "i",
    "mera":    "my",
    "mere":    "my",
    "kiya":    "did",
    "nahi":    "no",
    "nahin":   "not",
    "abhi":    "now",
    "thoda":   "little",
    "bahut":   "very",
    "zyada":   "more",
    "bohot":   "very",
    "sab":     "all",
    "pura":    "whole",
    "kal":     "yesterday",
    "aane":    "coming",
    "jana":    "going",
    "karna":   "doing",
    "hona":    "being",
    "wala":    "one who",
    "wali":    "one who",
    "raat":    "night",
    "subah":   "morning",
    "shaam":   "evening",
    "dard":    "pain",
    "taklif":  "trouble",
    "bimar":   "sick",
    "dawai":   "medicine",
    "doctor":  "doctor",
    "aspatal": "hospital",
    "bukhar":  "fever",
    "khansi":  "cough",
    "sardard": "headache",
    "ulti":    "vomiting",
    "daane":   "rash",
    "thakaan": "fatigue",
    "kamzor":  "weak",
}


def transliterate_hindi(text: str) -> str:
    tokens = text.split()
    mapped = [HINDI_TO_ENGLISH_MAP.get(t, t) for t in tokens]
    return " ".join(mapped)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Stopword removal (English + romanised Hindi)
# ─────────────────────────────────────────────────────────────────────────────
ENGLISH_STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "of", "for",
    "and", "or", "but", "so", "yet", "nor", "if", "as", "with", "by",
    "from", "that", "this", "these", "those", "was", "were", "are",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "may", "might", "must", "can",
    "could", "not", "no", "its", "my", "your", "our", "their", "his",
    "her", "we", "they", "he", "she", "i", "me", "him", "us", "them",
    "what", "which", "who", "when", "where", "why", "how", "all", "each",
    "any", "both", "few", "more", "most", "other", "some", "such",
    "than", "too", "very", "just", "also", "again", "then", "once",
    "am", "about", "after", "before", "between", "into", "through",
    "during", "up", "down", "out", "off", "over", "under", "again",
}

HINDI_STOPWORDS = {
    "hai", "hain", "tha", "thi", "the", "ho", "hoga", "hogi",
    "ka", "ki", "ke", "ko", "se", "mein", "me", "par", "pe",
    "aur", "ya", "lekin", "magar", "toh", "bhi", "hi", "na",
    "nahi", "nahin", "mat", "kya", "kyun", "kab", "kahan", "kaun",
    "woh", "wo", "yeh", "ye", "agar", "tab", "jab", "jo",
    "do", "ek", "iss", "us", "unka", "unki", "unke", "mera",
    "meri", "mere", "apna", "apni", "apne", "sab", "koi",
}

ALL_STOPWORDS = ENGLISH_STOPWORDS | HINDI_STOPWORDS


def remove_stopwords(text: str) -> str:
    tokens = text.split()
    filtered = [t for t in tokens if t not in ALL_STOPWORDS and len(t) > 1]
    return " ".join(filtered)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Idiom / figurative-phrase blocklist
# ─────────────────────────────────────────────────────────────────────────────
IDIOM_BLOCKLIST = [
    r"bieber fever",
    r"gold fever",
    r"world cup fever",
    r"fever pitch",
    r"what a headache",
    r"such a headache",
    r"real headache",
    r"total headache",
    r"gave me chills",
    r"gives me chills",
    r"sick burn",
    r"so sick\b.*\b(song|beat|track|game)",
    r"sick at (basketball|football|soccer|gaming)",
    r"dost ki shadi ka fever",
    r"chills aa gaye",
    r"headache ho jata",
    r"cricket fever",
    r"election fever",
    r"monsoon fever",
    r"shopping fever",
    r"movie fever",
]
IDIOM_PATTERN = re.compile("|".join(IDIOM_BLOCKLIST), re.IGNORECASE)


def rule_based_flag(post: str) -> bool:
    """Returns True if the post matches a known figurative/idiom pattern."""
    return bool(IDIOM_PATTERN.search(str(post)))


# ─────────────────────────────────────────────────────────────────────────────
# Master clean_text pipeline
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Full NLP preprocessing pipeline:
    emoji strip → lowercase → URL removal → typo correction →
    Hindi transliteration → punctuation removal → stopword removal
    """
    text = strip_emoji(str(text))
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)     # remove URLs
    text = re.sub(r"@\w+|#\w+", " ", text)           # remove @mentions and #hashtags
    text = correct_typos(text)                        # fix common misspellings
    text = transliterate_hindi(text)                  # romanised Hindi → English
    text = re.sub(r"[^a-z0-9\s]", " ", text)         # remove remaining punctuation
    text = remove_stopwords(text)                     # drop stopwords
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# NoiseFilter class
# ─────────────────────────────────────────────────────────────────────────────
class NoiseFilter:
    """Combines the full NLP preprocessing pipeline with either TF-IDF or
    BERT-based embeddings to classify posts as genuinely disease-relevant or
    figurative noise.
    """

    def __init__(self, method: str = "tfidf", max_features: int = 600):
        self.method = method
        self.max_features = max_features
        self.clf = LogisticRegression(max_iter=1500, class_weight="balanced", C=1.5)

        if self.method == "bert":
            try:
                import torch
                from transformers import AutoTokenizer, AutoModel
                self.torch = torch
                self.tokenizer = AutoTokenizer.from_pretrained(
                    "bert-base-uncased", local_files_only=True)
                self.model = AutoModel.from_pretrained(
                    "bert-base-uncased", local_files_only=True)
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model = self.model.to(self.device)
                self.model.eval()
                print("NoiseFilter: Successfully loaded offline BERT model.")
            except Exception as e:
                print(f"NoiseFilter: Failed to load BERT ({e}). Falling back to TF-IDF.")
                self.method = "tfidf"

        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=(1, 3),     # unigrams + bigrams + trigrams
                min_df=2,
                sublinear_tf=True,      # apply log(1+tf) to reduce frequency dominance
                analyzer="word",
            )

    def _get_bert_embeddings(self, posts: pd.Series) -> np.ndarray:
        clean_posts = posts.apply(clean_text).tolist()
        embeddings = []
        batch_size = 64

        with self.torch.no_grad():
            for i in range(0, len(clean_posts), batch_size):
                batch = clean_posts[i:i + batch_size]
                inputs = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=64, return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**inputs)
                # Mean pooling with attention mask
                mask = inputs["attention_mask"].unsqueeze(-1)
                emb = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                embeddings.append(emb.cpu().numpy())

        return np.concatenate(embeddings, axis=0)

    def fit(self, posts: pd.Series, labels: pd.Series):
        if self.method == "bert":
            X = self._get_bert_embeddings(posts)
        else:
            clean = posts.apply(clean_text)
            X = self.vectorizer.fit_transform(clean)
        self.clf.fit(X, labels)
        return self

    def predict_proba(self, posts: pd.Series) -> np.ndarray:
        if self.method == "bert":
            X = self._get_bert_embeddings(posts)
        else:
            clean = posts.apply(clean_text)
            X = self.vectorizer.transform(clean)
        return self.clf.predict_proba(X)[:, 1]

    def clean_dataframe(self, df: pd.DataFrame,
                        post_col: str = "post",
                        threshold: float = 0.5) -> pd.DataFrame:
        df = df.copy()
        rule_hit = df[post_col].apply(rule_based_flag)
        ml_score = self.predict_proba(df[post_col])
        # Hard-suppress idiom-flagged posts (cap their ML score to 0.15)
        final_score = np.where(rule_hit, np.minimum(ml_score, 0.15), ml_score)
        df["relevance_score"] = final_score.round(4)
        df["is_relevant"] = (df["relevance_score"] >= threshold).astype(int)
        df["flagged_by_rule"] = rule_hit
        return df


def evaluate_noise_filter(model: NoiseFilter, test_df: pd.DataFrame,
                           post_col: str = "post",
                           label_col: str = "is_relevant_label"):
    cleaned = model.clean_dataframe(test_df, post_col=post_col)
    report = classification_report(
        test_df[label_col], cleaned["is_relevant"],
        output_dict=True, zero_division=0,
    )
    return report, cleaned
