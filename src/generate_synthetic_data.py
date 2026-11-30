"""
generate_synthetic_data.py  (upgraded multi-disease & realistic noise version)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from schema import DISEASE_KEYWORDS, FIGURATIVE_PRONE_KEYWORDS, DISEASE_GROUPS, WINDOW_DAYS

RNG = np.random.default_rng(42)

LOCATIONS = ["Mumbai", "Delhi", "Bengaluru", "Kolkata", "Chennai"]
N_DAYS = WINDOW_DAYS
N_YEARS = max(1, N_DAYS // 365)  # shared by make_outbreak_schedule and build_location_series
START_DATE = pd.Timestamp.now().normalize() - pd.Timedelta(days=WINDOW_DAYS - 1)
DATES = pd.date_range(START_DATE, periods=N_DAYS, freq="D")
SOCIAL_SOURCES = ["twitter", "reddit", "instagram"]

# Helper to inject typos/misspellings
def inject_typos(word: str) -> str:
    if RNG.random() > 0.15:
        return word
    typo_map = {
        "fever": ["feever", "feverr", "fevera"],
        "cough": ["coughh", "couggh", "cogh"],
        "nausea": ["nauseous", "nauseaa", "nauseaa"],
        "chills": ["chils", "chillss", "chillsa"],
        "headache": ["headeche", "headach", "hedache"],
        "body ache": ["bodyy ache", "bodyache", "body achee"],
    }
    if word in typo_map:
        return RNG.choice(typo_map[word])
    return word + word[-1] if len(word) > 3 else word

# --- Multi-disease genuine symptom templates (is_relevant = 1) ----------------------
GENUINE_TEMPLATES_INFLUENZA = [
    # English
    "so many people at work have {kw} this week, feels like something is going around",
    "third person in my building sick with {kw}",
    "anyone else's kid coming home from school with {kw}? ours has had it 3 days",
    "emergency room wait was 4 hours, doctor said lots of {kw} cases this week",
    "been in bed for two days straight with {kw}, worst I've felt in years",
    # Hindi-English Code-Mixed
    "mujhe bohot {kw} ho gaya hai, throat pain bhi hai aur cold bhi",
    "bachhe ko high {kw} hai do din se, cold syrup de diya hai",
    "gale me kharas hai aur mild {kw} lag raha hai",
    "aaj office nahi jaa paunga, severe {kw} aur fatigue hai yaar",
]

GENUINE_TEMPLATES_DENGUE = [
    # English
    "local clinic is packed today, lots of dengue-like symptoms and {kw} going around {location}",
    "my whole family caught something, mainly severe {kw} and rash, hope it's not serious",
    "missed work again because of {kw} and joint pain, seems like half the neighborhood is down",
    "joints hurt so bad, running high {kw} for 4 days now",
    # Hindi-English Code-Mixed
    "poora body ache ho raha hai aur {kw} bhi hai, lagta hai dengue hai",
    "vomiting jaise feeling hai aur high {kw} hai, joints paining like crazy",
    "rash ho gaye hain haath me aur extreme {kw} aur muscle pain hai",
    "doctor ne checkup bola hai, platelet low lag rahe hain, extreme fatigue and {kw}",
]

# --- Figurative/idiomatic uses of the SAME keyword (is_relevant = 0) --------
FIGURATIVE_TEMPLATES = {
    "fever": [
        "Bieber fever hit the whole school this week",
        "I got fever watching this, that movie was so intense",
        "gold fever swept the mining town in the story",
        "world cup fever has taken over {location} completely",
        "dost ki shadi ka fever chadha hai sabpe",
    ],
    "headache": [
        "this project has been such a headache all month",
        "traffic in {location} today was a real headache",
        "dealing with the landlord is a total headache",
        "mumbai local me travel karna is a severe headache",
    ],
    "chills": [
        "that horror movie gave me actual chills",
        "her voice in that song gives me chills every time",
        "horror film dekh ke chills aa gaye boss",
    ],
    "sick": [
        "that new song is so sick, on repeat all day",
        "sick burn dude, he did not see that coming",
        "kya sick beat hai bhai, loop pe chal raha hai",
    ],
    "body ache": [
        "my heart aches watching the news about {location} today",
    ],
}

# --- Unrelated/sarcastic uses (is_relevant = 0) ---
SARCASTIC_TEMPLATES = [
    "cough cough sure {location} traffic is 'fine' today",
    "oh great, another 'headache' of a Monday in {location}",
    "nauseating how bad this new policy in {location} is",
    "politicians telling lies is giving me a headache in {location}",
]

# --- Mixed genuine + figurative (Ambiguous noise filter cases) ---
# Some contain a real symptom and a figurative word, or vice versa, to make NLP harder
MIXED_TEMPLATES = [
    "had to skip work because of severe {kw}, but watching the match on TV gives me chills",
    "my body aches because of the heavy gym workout, not because I am sick",
    "world cup fever has hit me, but I also have a real sore throat and {kw}",
]

NEWS_OUTBREAK_TEMPLATES = [
    "Health officials in {location} confirm rise in {kw} cases",
    "{location} clinics report surge in patients with {kw}",
    "Local health department monitoring cluster of {kw} in {location}",
    "Schools in {location} report increased absences linked to {kw}",
    "{location} hospital sees uptick in emergency visits for {kw}",
]
NEWS_FIGURATIVE_TEMPLATES = [
    "Local team's 'fever pitch' finish stuns fans in {location}",
    "Housing market 'fever' cools slightly in {location} this quarter",
    "{location} council calls new zoning rule a 'headache' for developers",
]


def logistic_curve(length, midpoint, steepness=0.25, amplitude=1.0):
    x = np.arange(length)
    return amplitude / (1 + np.exp(-steepness * (x - midpoint)))


def make_outbreak_schedule():
    schedule = []
    for location in LOCATIONS:
        # 2-3 outbreaks per location per year (realistic seasonal cadence), scaled to
        # the actual window length -- N_DAYS used to be hardcoded to 365 so this was
        # just "2-3 outbreaks" full stop, but that stopped being correct the moment
        # N_DAYS could be anything else: leaving it fixed would spread the same
        # handful of events across a longer window instead of adding more of them,
        # which is the opposite of what a longer window is for (more outbreak events
        # -> tighter confidence intervals on every metric downstream).
        #
        # Drawn as a SUM of independent per-year draws, not one draw times n_years --
        # multiplying a single RNG.integers(2,4) by 3 only ever lands on 6 or 9 (each
        # 50% likely), so any one location could realize 20% below the intended ~7.5
        # average just from that draw going low. Summing 3 independent per-year draws
        # (each still 2 or 3) keeps the same 2-3-per-year cadence but concentrates the
        # total closer to the mean (6/7/8/9 at ~12.5/37.5/37.5/12.5%) the same way
        # summing independent samples always does -- lower-variance without changing
        # what "2-3 outbreaks a year" means.
        n_outbreaks = sum(RNG.integers(2, 4) for _ in range(N_YEARS))
        used_days = []
        for _ in range(n_outbreaks):
            for _try in range(100):
                # Spread outbreaks across the year, at least 80 days apart
                onset = RNG.integers(20, N_DAYS - 60)
                if all(abs(onset - u) > 80 for u in used_days):
                    used_days.append(onset)
                    break
            duration = RNG.integers(25, 45)   # realistic outbreak duration for 365-day window
            peak_cases = RNG.integers(80, 400)
            lead_search = RNG.integers(7, 18)
            lead_social = RNG.integers(4, 12)
            lag_news = RNG.integers(0, 5)
            lag_credible = RNG.integers(4, 10)
            disease_type = RNG.choice(["influenza", "dengue"])

            schedule.append(dict(
                location=location, onset=onset, duration=duration,
                peak_cases=peak_cases, lead_search=lead_search,
                lead_social=lead_social, lag_news=lag_news, lag_credible=lag_credible,
                disease_type=disease_type
            ))
    return pd.DataFrame(schedule)


def build_location_series(location, outbreaks):
    # Track separate official curves for influenza and dengue
    official_influenza = np.zeros(N_DAYS)
    official_dengue = np.zeros(N_DAYS)
    
    search = RNG.normal(20, 4, N_DAYS).clip(min=0)
    social_vol = RNG.poisson(8, N_DAYS).astype(float)
    news_vol = RNG.poisson(0.4, N_DAYS).astype(float)

    loc_outbreaks = outbreaks[outbreaks.location == location]
    for _, ob in loc_outbreaks.iterrows():
        onset, dur = int(ob.onset), int(ob.duration)
        curve = logistic_curve(dur, midpoint=dur * 0.35, steepness=0.2, amplitude=ob.peak_cases)
        curve = curve * (1 - logistic_curve(dur, midpoint=dur * 0.75, steepness=0.15, amplitude=1.0) * 0.85)
        end = min(onset + dur, N_DAYS)
        
        if ob.disease_type == "influenza":
            official_influenza[onset:end] += curve[: end - onset]
        else:
            official_dengue[onset:end] += curve[: end - onset]

        s_start = max(0, onset - int(ob.lead_search)); s_end = min(s_start + dur, N_DAYS)
        search[s_start:s_end] += curve[: s_end - s_start] * 0.35

        soc_start = max(0, onset - int(ob.lead_social)); soc_end = min(soc_start + dur, N_DAYS)
        social_vol[soc_start:soc_end] += curve[: soc_end - soc_start] * 0.15

        n_start = min(onset + int(ob.lag_news), N_DAYS - 1); n_end = min(n_start + dur, N_DAYS)
        news_vol[n_start:n_end] += curve[: n_end - n_start] * 0.03

    # Add query confounders -- same per-year density + lower-variance summing
    # argument as n_outbreaks above (this scaling was missing before; the "fewer
    # for 90-day window" comment was already stale evidence of that, left over
    # from an earlier N_DAYS value that was never propagated here).
    n_confounders = sum(RNG.integers(1, 4) for _ in range(N_YEARS))
    for _ in range(n_confounders):
        day = RNG.integers(0, N_DAYS - 10)
        width = RNG.integers(3, 10)
        amp = RNG.uniform(15, 35)
        end = min(day + width, N_DAYS)
        search[day:end] += amp * np.hanning(end - day)
        social_vol[day:end] += (amp * 0.12) * np.hanning(end - day)

    search = search.clip(0, 100)
    social_vol = social_vol.clip(min=0).round().astype(int)
    news_vol = news_vol.clip(min=0).round().astype(int)
    official_influenza = official_influenza.round().astype(int)
    official_dengue = official_dengue.round().astype(int)
    return official_influenza, official_dengue, search, social_vol, news_vol


def get_active_disease_on_day(day, loc_outbreaks):
    active_types = []
    for _, ob in loc_outbreaks.iterrows():
        onset = int(ob.onset)
        duration = int(ob.duration)
        if onset <= day < onset + duration:
            active_types.append(ob.disease_type)
    if active_types:
        return RNG.choice(active_types)
    return None


def make_social_posts(location, n_relevant, n_irrelevant, active_disease=None):
    """Returns list of (post, disease_keyword, is_relevant, source)."""
    rows = []
    
    # 1. Generate relevant posts
    for _ in range(n_relevant):
        dtype = active_disease if active_disease else RNG.choice(["influenza", "dengue"])
        kws = DISEASE_GROUPS[dtype]
        kw = RNG.choice(kws)
        
        # Select appropriate templates
        templates = GENUINE_TEMPLATES_INFLUENZA if dtype == "influenza" else GENUINE_TEMPLATES_DENGUE
        text = RNG.choice(templates).format(kw=kw, location=location)
        
        # Inject misspelling with 15% chance
        text = text.replace(kw, inject_typos(kw))
        rows.append((text, kw, 1, RNG.choice(SOCIAL_SOURCES)))
        
    # 2. Generate irrelevant (noise) posts
    for _ in range(n_irrelevant):
        rand_val = RNG.random()
        if rand_val < 0.5:
            # Standard figurative
            kw = RNG.choice(list(FIGURATIVE_PRONE_KEYWORDS))
            templates = FIGURATIVE_TEMPLATES.get(kw, FIGURATIVE_TEMPLATES["fever"])
            text = RNG.choice(templates).format(location=location)
        elif rand_val < 0.75:
            # Sarcastic
            kw = RNG.choice(["cough", "headache", "nausea"])
            text = RNG.choice(SARCASTIC_TEMPLATES).format(location=location)
        else:
            # Mixed genuine + figurative (hard cases)
            kw = RNG.choice(DISEASE_KEYWORDS)
            text = RNG.choice(MIXED_TEMPLATES).format(kw=kw, location=location)
            
        text = text.replace(kw, inject_typos(kw))
        rows.append((text, kw, 0, RNG.choice(SOCIAL_SOURCES)))
        
    return rows


def make_news_posts(location, is_outbreak_period, active_disease=None):
    dtype = active_disease if active_disease else RNG.choice(["influenza", "dengue"])
    kw = RNG.choice(DISEASE_GROUPS[dtype])
    
    if is_outbreak_period and RNG.random() < 0.85:
        text = RNG.choice(NEWS_OUTBREAK_TEMPLATES).format(kw=kw, location=location)
        is_relevant = 1
    else:
        text = RNG.choice(NEWS_FIGURATIVE_TEMPLATES).format(location=location)
        kw = "fever" if "fever" in text.lower() else "headache"
        is_relevant = 0
    source = RNG.choice(["news_api", "gdelt"])
    return text, kw, is_relevant, source


def main(out_dir="data/raw_source"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outbreaks = make_outbreak_schedule()
    outbreaks.to_csv(out_dir / "outbreak_schedule.csv", index=False)

    ground_truth_rows, trend_rows = [], []
    social_rows, news_rows, credible_rows = [], [], []

    for location in LOCATIONS:
        off_flu, off_dengue, search, social_vol, news_vol = build_location_series(location, outbreaks)
        loc_outbreaks = outbreaks[outbreaks.location == location]

        for i, date in enumerate(DATES):
            ground_truth_rows.append(dict(
                date=date, location=location,
                official_cases_influenza=int(off_flu[i]),
                official_cases_dengue=int(off_dengue[i]),
                official_cases=int(off_flu[i] + off_dengue[i])
            ))
            trend_rows.append(dict(date=date, location=location, search_index=round(float(search[i]), 2)))

            active_disease = get_active_disease_on_day(i, loc_outbreaks)
            
            baseline_vol = 8
            boost = max(0, social_vol[i] - baseline_vol)
            n_relevant = min(int(boost * RNG.uniform(0.4, 0.8)), social_vol[i])
            n_irrelevant = max(social_vol[i] - n_relevant, 0)
            
            for text, kw, is_rel, source in make_social_posts(location, n_relevant, n_irrelevant, active_disease):
                social_rows.append(dict(post=text, date=date, location=location,
                                         disease_keyword=kw, source=source, is_relevant_label=is_rel))

            is_outbreak_period = boost > 3
            for _ in range(news_vol[i]):
                text, kw, is_rel, source = make_news_posts(location, is_outbreak_period, active_disease)
                news_rows.append(dict(post=text, date=date, location=location,
                                       disease_keyword=kw, source=source, is_relevant_label=is_rel))

        # Weekly aggregate bulletins (separately for influenza and dengue)
        for week_start in range(0, N_DAYS, 7):
            week_end = min(week_start + 7, N_DAYS)
            weekly_flu = int(off_flu[week_start:week_end].sum())
            weekly_dengue = int(off_dengue[week_start:week_end].sum())
            publish_day = min(week_end + 7, N_DAYS - 1)
            
            credible_rows.append(dict(
                date=DATES[publish_day], location=location, source="government_bulletin",
                metric="weekly_confirmed_cases_influenza", value=weekly_flu,
            ))
            credible_rows.append(dict(
                date=DATES[publish_day], location=location, source="government_bulletin",
                metric="weekly_confirmed_cases_dengue", value=weekly_dengue,
            ))
            credible_rows.append(dict(
                date=DATES[publish_day], location=location, source="government_bulletin",
                metric="weekly_confirmed_cases", value=weekly_flu + weekly_dengue,
            ))
            
        for _, ob in loc_outbreaks.iterrows():
            confirm_day = min(int(ob.onset) + int(ob.lag_credible), N_DAYS - 1)
            credible_rows.append(dict(
                date=DATES[confirm_day], location=location, source="trusted_news_confirmed",
                metric=f"outbreak_confirmation_{ob.disease_type}", value=1,
            ))
            credible_rows.append(dict(
                date=DATES[confirm_day], location=location, source="trusted_news_confirmed",
                metric="outbreak_confirmation", value=1,
            ))

    pd.DataFrame(ground_truth_rows).to_csv(out_dir / "ground_truth.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(out_dir / "search_trends.csv", index=False)
    pd.DataFrame(social_rows).to_csv(out_dir / "social_raw.csv", index=False)
    pd.DataFrame(news_rows).to_csv(out_dir / "news_raw.csv", index=False)
    pd.DataFrame(credible_rows).to_csv(out_dir / "credible_sources.csv", index=False)

    print(f"Wrote {len(ground_truth_rows)} ground-truth rows")
    print(f"Wrote {len(trend_rows)} search-trend rows")
    print(f"Wrote {len(social_rows)} raw social posts")
    print(f"Wrote {len(news_rows)} raw news posts")
    print(f"Wrote {len(credible_rows)} credible-source records")


if __name__ == "__main__":
    main()
