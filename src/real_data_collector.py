"""
real_data_collector.py
======================
Collects REAL disease surveillance data for the past WINDOW_DAYS days
(see schema.py; 3 years as of writing) across 5 major Indian cities
(Mumbai, Delhi, Bengaluru, Kolkata, Chennai).

Data sources (in order of reliability):
  ✅ Google News RSS       — disease headlines per city (no API key needed)
  ✅ Times of India RSS    — Indian health/disease news (no API key needed)
  ✅ NewsAPI               — broad news search (FREE API key from newsapi.org)
  ✅ GDELT DOC 2.0         — global news, huge source coverage (no API key needed)
  ✅ Google Trends         — search interest index (works from local machine)
  ✅ Wikipedia Pageviews   — fallback search-interest signal if Trends fails
                             (no key, works from anywhere -- see collect_
                             wikipedia_pageviews)
  ⛔ Reddit PRAW           — OFF by default, see policy note in run()'s docstring.
                             Reddit's June 2026 policy bars training ML models on
                             its data without written approval; GDELT/Mastodon
                             replace it as this project's real news/social signals.
  ✅ Mastodon              — public hashtag timelines, no key/auth needed
  ✅ WHO FluNet            — real India weekly influenza surveillance (no key)
  🔑 data.gov.in           — generic fetcher, needs your own free API key +
                             a resource_id (see collect_data_gov_in)
  ⛔ NCDC India/HealthMap/ProMED-mail — NOT implemented; see run()'s docstring
                             for why (unreachable / no free API / JS-only site)

Run this script from your LOCAL machine for best results:
    python src/real_data_collector.py

Or call run() from ingest.py to auto-integrate.
"""

import os
import sys
import time
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from schema import WINDOW_DAYS

# ── Configuration ─────────────────────────────────────────────────────────────
# WINDOW_DAYS comes from schema.py -- shared with generate_synthetic_data.py so
# the real and synthetic date ranges can't drift apart. They used to each
# hardcode their own value (both happened to be 364) independently.
END_DATE   = datetime.now()
START_DATE = END_DATE - timedelta(days=WINDOW_DAYS - 1)
LOCATIONS  = ["Mumbai", "Delhi", "Bengaluru", "Kolkata", "Chennai"]

# Disease keywords to search for in each city
DISEASE_KEYWORDS = [
    "fever", "dengue", "malaria", "influenza", "flu",
    "chikungunya", "typhoid", "cholera", "disease outbreak",
    "viral fever", "seasonal flu",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

OUT_DIR = Path("data/raw_source")


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 1: Google News RSS  (FREE, no key, works everywhere)
# ─────────────────────────────────────────────────────────────────────────────
def collect_google_news_rss(out_dir: Path) -> int:
    """
    Fetches real disease news headlines from Google News RSS for each city.
    Query format: https://news.google.com/rss/search?q=<query>&hl=en-IN&gl=IN&ceid=IN:en

    No API key required. Works from any IP (local or cloud).
    Returns number of articles collected.
    """
    rows = []
    total_fetched = 0

    for loc in LOCATIONS:
        for kw in DISEASE_KEYWORDS[:6]:   # use top-6 keywords to stay polite
            query   = f"{kw} {loc} India"
            url     = (f"https://news.google.com/rss/search"
                       f"?q={requests.utils.quote(query)}"
                       f"&hl=en-IN&gl=IN&ceid=IN:en")
            try:
                resp = requests.get(url, headers=HEADERS, timeout=12)
                if resp.status_code != 200:
                    print(f"  [GoogleNews] {loc}/{kw}: HTTP {resp.status_code}")
                    continue

                root = ET.fromstring(resp.content)
                items = root.findall(".//item")
                count = 0
                for item in items:
                    title   = (item.findtext("title")       or "").strip()
                    pub_str = (item.findtext("pubDate")     or "").strip()
                    link    = (item.findtext("link")        or "").strip()

                    # Parse date
                    try:
                        pub_dt = datetime.strptime(pub_str[:25], "%a, %d %b %Y %H:%M:%S")
                    except Exception:
                        pub_dt = END_DATE   # fallback to today

                    # Only keep articles within our window (WINDOW_DAYS)
                    if pub_dt < START_DATE:
                        continue

                    rows.append({
                        "post":             title,
                        "date":             pub_dt.strftime("%Y-%m-%d"),
                        "location":         loc,
                        "disease_keyword":  kw,
                        "source":           "google_news_rss",
                        "url":              link,
                        "is_relevant_label": 1,
                    })
                    count += 1

                total_fetched += count
                print(f"  [GoogleNews] {loc} / {kw!r}: {count} articles")

            except Exception as e:
                print(f"  [GoogleNews] {loc}/{kw}: error – {e}")

            time.sleep(1.5)   # be polite to Google

    if rows:
        out_path = out_dir / "news_google_rss.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ Google News RSS → saved {total_fetched} articles to {out_path}")
    else:
        print("  ⚠ Google News RSS → no articles collected")
    return total_fetched


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 2: Times of India Health RSS  (FREE, no key, Indian news focus)
# ─────────────────────────────────────────────────────────────────────────────
TOI_RSS_FEEDS = {
    "health":    "https://timesofindia.indiatimes.com/rssfeeds/3908999.cms",
    "india":     "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms",
    "city_news": "https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms",
}

LOCATION_ALIASES = {
    "Mumbai":    ["mumbai", "bombay", "maharashtra"],
    "Delhi":     ["delhi", "new delhi", "ncr"],
    "Bengaluru": ["bengaluru", "bangalore", "karnataka"],
    "Kolkata":   ["kolkata", "calcutta", "west bengal"],
    "Chennai":   ["chennai", "madras", "tamil nadu"],
}

DISEASE_RE = re.compile(
    r"\b(fever|dengue|malaria|influenza|flu|chikungunya|typhoid|cholera|"
    r"disease|outbreak|epidemic|infection|viral|symptoms)\b",
    re.IGNORECASE,
)


def collect_toi_rss(out_dir: Path) -> int:
    """
    Fetches real health & India news from Times of India RSS feeds.
    Filters articles that mention any of our 5 cities AND a disease keyword.
    Returns number of articles collected.
    """
    rows = []
    total_fetched = 0

    for feed_name, url in TOI_RSS_FEEDS.items():
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                print(f"  [TOI RSS] {feed_name}: HTTP {resp.status_code}")
                continue

            root  = ET.fromstring(resp.content)
            items = root.findall(".//item")

            for item in items:
                title   = (item.findtext("title")       or "").strip()
                desc    = (item.findtext("description") or "").strip()
                pub_str = (item.findtext("pubDate")     or "").strip()
                link    = (item.findtext("link")        or "").strip()
                text    = (title + " " + desc).lower()

                # Must mention a disease-related term
                if not DISEASE_RE.search(text):
                    continue

                # Parse date
                try:
                    pub_dt = datetime.strptime(pub_str[:25], "%a, %d %b %Y %H:%M:%S")
                except Exception:
                    pub_dt = END_DATE

                if pub_dt < START_DATE:
                    continue

                # Map to one of our 5 cities
                matched_loc = None
                for loc, aliases in LOCATION_ALIASES.items():
                    if any(alias in text for alias in aliases):
                        matched_loc = loc
                        break

                if matched_loc is None:
                    matched_loc = "Delhi"   # generic India articles → Delhi bucket

                # Detect primary disease keyword
                kw_match = DISEASE_RE.search(text)
                kw = kw_match.group(0).lower() if kw_match else "disease"

                rows.append({
                    "post":             title,
                    "date":             pub_dt.strftime("%Y-%m-%d"),
                    "location":         matched_loc,
                    "disease_keyword":  kw,
                    "source":           "toi_rss",
                    "url":              link,
                    "is_relevant_label": 1,
                })
                total_fetched += 1

            print(f"  [TOI RSS] {feed_name}: {total_fetched} disease articles so far")

        except Exception as e:
            print(f"  [TOI RSS] {feed_name}: error – {e}")

        time.sleep(1)

    if rows:
        out_path = out_dir / "news_toi_rss.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ TOI RSS → saved {total_fetched} articles to {out_path}")
    else:
        print("  ⚠ TOI RSS → no disease articles collected")
    return total_fetched


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 3: NewsAPI  (FREE tier: 100 req/day, sign up at newsapi.org)
# ─────────────────────────────────────────────────────────────────────────────
def collect_newsapi(api_key: str, out_dir: Path) -> int:
    """
    Fetches disease news using NewsAPI.org.
    Free tier: 100 requests/day, 30-day historical window.

    Get a free key at: https://newsapi.org/register
    Then call: collect_newsapi(api_key='YOUR_KEY_HERE', out_dir=...)
    """
    if not api_key or api_key == "YOUR_NEWSAPI_KEY":
        print("  [NewsAPI] No API key provided – skipping. Get one free at newsapi.org")
        return 0

    rows = []
    total = 0
    # NewsAPI free tier only goes back 30 days
    window_start = max(START_DATE, END_DATE - timedelta(days=29))

    for loc in LOCATIONS:
        query = f"disease OR fever OR dengue OR flu {loc}"
        params = {
            "q":        query,
            "from":     window_start.strftime("%Y-%m-%d"),
            "to":       END_DATE.strftime("%Y-%m-%d"),
            "language": "en",
            "sortBy":   "publishedAt",
            "pageSize": 100,
            "apiKey":   api_key,
        }
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything", params=params, timeout=15
            )
            data = resp.json()
            articles = data.get("articles", [])
            for art in articles:
                pub_str = art.get("publishedAt", "")[:10]
                rows.append({
                    "post":             art.get("title", ""),
                    "date":             pub_str,
                    "location":         loc,
                    "disease_keyword":  "disease",
                    "source":           "newsapi",
                    "url":              art.get("url", ""),
                    "is_relevant_label": 1,
                })
            total += len(articles)
            print(f"  [NewsAPI] {loc}: {len(articles)} articles")
        except Exception as e:
            print(f"  [NewsAPI] {loc}: error – {e}")
        time.sleep(0.5)

    if rows:
        out_path = out_dir / "news_newsapi.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ NewsAPI → saved {total} articles to {out_path}")
    return total


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 4: Reddit PRAW  (FREE API key from reddit.com/prefs/apps)
# ─────────────────────────────────────────────────────────────────────────────
def collect_reddit(client_id: str, client_secret: str,
                   user_agent: str, out_dir: Path) -> int:
    """
    Fetches real symptom/disease posts from Indian subreddits.
    Subreddits: r/india, r/mumbai, r/delhi, r/bangalore, r/kolkata, r/Chennai

    Get a FREE API key at: https://www.reddit.com/prefs/apps
      → Click 'create another app' → choose 'script'
      → client_id = the short string under your app name
      → client_secret = the 'secret' field

    Usage:
        collect_reddit(
            client_id='YOUR_CLIENT_ID',
            client_secret='YOUR_CLIENT_SECRET',
            user_agent='outbreak_detector/1.0 by u/YOUR_USERNAME',
            out_dir=out_dir
        )
    """
    if not client_id or client_id == "YOUR_REDDIT_CLIENT_ID":
        print("  [Reddit] No API key provided – skipping.")
        print("           → Sign up free at: https://www.reddit.com/prefs/apps")
        return 0

    try:
        import praw
    except ImportError:
        print("  [Reddit] praw not installed. Run: pip install praw")
        return 0

    SUBREDDITS = {
        "Mumbai":    "mumbai",
        "Delhi":     "delhi",
        "Bengaluru": "bangalore",
        "Kolkata":   "kolkata",
        "Chennai":   "Chennai",
    }
    SEARCH_QUERIES = ["fever", "sick", "dengue", "malaria", "flu", "hospital", "disease"]

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )

    rows = []
    total = 0

    for loc, sub in SUBREDDITS.items():
        for query in SEARCH_QUERIES[:4]:
            try:
                for post in reddit.subreddit(sub).search(query, limit=50, time_filter="year"):
                    pub_dt = datetime.fromtimestamp(post.created_utc)
                    if pub_dt < START_DATE:
                        continue
                    rows.append({
                        "post":             post.title + " " + (post.selftext or "")[:200],
                        "date":             pub_dt.strftime("%Y-%m-%d"),
                        "location":         loc,
                        "disease_keyword":  query,
                        "source":           "reddit",
                        "url":              f"https://reddit.com{post.permalink}",
                        "is_relevant_label": -1,  # will be labeled by NoiseFilter
                    })
                    total += 1
                time.sleep(1)
            except Exception as e:
                print(f"  [Reddit] {sub}/{query}: {e}")

    if rows:
        out_path = out_dir / "social_reddit.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ Reddit → saved {total} posts to {out_path}")
    return total


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 5: Google Trends via pytrends  (FREE, works from LOCAL machine)
# ─────────────────────────────────────────────────────────────────────────────
GEO_CODES = {
    "Mumbai":    "IN-MH",
    "Delhi":     "IN-DL",
    "Bengaluru": "IN-KA",
    "Kolkata":   "IN-WB",
    "Chennai":   "IN-TN",
}

def collect_google_trends(out_dir: Path) -> bool:
    """
    Collects real Google Trends search interest for disease keywords.

    ⚠ NOTE: Google Trends blocks requests from cloud/datacenter IPs.
       This function ONLY works when run from a LOCAL machine.

    Returns True on success, False if blocked or pytrends unavailable.
    """
    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("  [Trends] pytrends not installed. Run: pip install pytrends")
        return False

    pytrends    = TrendReq(hl="en-IN", tz=330)
    kw_list     = ["fever", "dengue", "malaria", "flu", "viral fever"]
    timeframe   = (f"{START_DATE.strftime('%Y-%m-%d')} "
                   f"{END_DATE.strftime('%Y-%m-%d')}")
    rows        = []

    for loc, geo in GEO_CODES.items():
        try:
            pytrends.build_payload(kw_list, timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
            if df.empty:
                print(f"  [Trends] {loc}: no data returned")
                continue
            df = df.reset_index()
            df["search_index"] = df[kw_list].mean(axis=1)
            for _, row in df.iterrows():
                rows.append({
                    "date":         row["date"].strftime("%Y-%m-%d"),
                    "location":     loc,
                    "search_index": round(float(row["search_index"]), 2),
                })
            print(f"  [Trends] {loc}: {len(df)} weekly data points")
            time.sleep(5)   # polite delay
        except Exception as e:
            print(f"  [Trends] {loc}: {e}")
            return False

    if not rows:
        return False

    # Expand weekly → daily by forward-filling
    all_dates = pd.date_range(START_DATE.date(), END_DATE.date(), freq="D")
    expanded  = []
    trend_df  = pd.DataFrame(rows)
    trend_df["date"] = pd.to_datetime(trend_df["date"])

    for loc in LOCATIONS:
        sub = trend_df[trend_df.location == loc].set_index("date")
        sub = sub.reindex(all_dates).ffill().bfill()
        sub["location"] = loc
        sub = sub.reset_index().rename(columns={"index": "date"})
        expanded.append(sub)

    out_path = out_dir / "search_trends_real.csv"
    pd.concat(expanded, ignore_index=True).to_csv(out_path, index=False)
    print(f"\n  ✅ Google Trends → saved to {out_path}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 6: GDELT DOC 2.0  (FREE, no key, full historical global news archive)
# ─────────────────────────────────────────────────────────────────────────────
def collect_gdelt(out_dir: Path) -> int:
    """
    Fetches real disease-related news coverage from GDELT's free DOC 2.0 API
    (api.gdeltproject.org) -- no key required, covers years of historical
    global news updated every 15 minutes, and is explicitly built for
    research/analytical use (just cite the project: gdeltproject.org).

    GDELT casts a much wider net than Google News/TOI RSS: it indexes tens
    of thousands of news sources worldwide (not just what Google's or TOI's
    own feed surfaces), so it should catch India disease coverage the other
    two miss -- at the cost of more noise from less India-specific outlets.

    Replaces Reddit as this project's second real social/news signal:
    Reddit's June 2026 Responsible Builder Policy explicitly bars using
    Reddit data -- commercial or not -- "to train machine learning or AI
    models" without express written approval, which is exactly what this
    pipeline does with collected data. GDELT carries no such restriction.

    ⚠ NOTE: like Google Trends and the Google News RSS refresh, GDELT's API
       was unreachable when tested from this project's cloud sandbox
       (empty/blocked response). Run this from your local machine for real
       results -- see README's "what could and couldn't be pulled live"
       section.
    """
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    rows = []
    total_fetched = 0

    for loc in LOCATIONS:
        for kw in DISEASE_KEYWORDS[:6]:   # same top-6 keywords as Google News RSS
            params = dict(
                query=f'"{kw}" "{loc}"',
                mode="ArtList",
                format="json",
                startdatetime=START_DATE.strftime("%Y%m%d%H%M%S"),
                enddatetime=END_DATE.strftime("%Y%m%d%H%M%S"),
                maxrecords=250,
                sort="DateDesc",
            )
            try:
                resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
                if resp.status_code != 200:
                    print(f"  [GDELT] {loc}/{kw}: HTTP {resp.status_code}")
                    continue

                data = resp.json()
                articles = data.get("articles", [])
                count = 0
                for a in articles:
                    seen = (a.get("seendate") or "")[:8]   # YYYYMMDD...
                    try:
                        pub_dt = datetime.strptime(seen, "%Y%m%d")
                    except Exception:
                        continue
                    if pub_dt < START_DATE:
                        continue

                    rows.append({
                        "post":             a.get("title", ""),
                        "date":             pub_dt.strftime("%Y-%m-%d"),
                        "location":         loc,
                        "disease_keyword":  kw,
                        "source":           "gdelt",
                        "url":              a.get("url", ""),
                        "is_relevant_label": 1,
                    })
                    count += 1

                total_fetched += count
                print(f"  [GDELT] {loc} / {kw!r}: {count} articles")

            except Exception as e:
                print(f"  [GDELT] {loc}/{kw}: error – {e}")

            time.sleep(5)   # GDELT rate-limits aggressively -- be extra polite

    if rows:
        out_path = out_dir / "news_gdelt.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ GDELT → saved {total_fetched} articles to {out_path}")
    else:
        print("  ⚠ GDELT → no articles collected")
    return total_fetched


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 7: Wikipedia Pageviews  (FREE, no key, fallback for Google Trends)
# ─────────────────────────────────────────────────────────────────────────────
WIKI_ARTICLES = ["Dengue_fever", "Influenza", "Malaria", "Chikungunya", "Cholera"]


def collect_wikipedia_pageviews(out_dir: Path) -> bool:
    """
    Fallback search-interest signal for when Google Trends is unreachable
    (see collect_google_trends's caveat -- it's blocked from cloud/datacenter
    IPs). Uses the Wikimedia REST API's pageviews-per-article endpoint: free,
    no key, and verified reachable from this project's own cloud sandbox
    (unlike Google Trends/GDELT/NCDC, which weren't).

    Pageviews aren't city-specific, so the same national daily signal is
    broadcast to all 5 tracked cities -- real data, but a coarser proxy than
    true per-city search interest would be. Writes to the same
    search_trends_real.csv target collect_google_trends uses, so
    ingest._use_real_trends picks up whichever one actually ran.
    """
    start_str = START_DATE.strftime("%Y%m%d")
    end_str   = END_DATE.strftime("%Y%m%d")
    daily = {}

    for article in WIKI_ARTICLES:
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
               f"en.wikipedia/all-access/user/{article}/daily/{start_str}/{end_str}")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                print(f"  [WikiViews] {article}: HTTP {resp.status_code}")
                continue
            for item in resp.json().get("items", []):
                day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()
                daily[day] = daily.get(day, 0) + item.get("views", 0)
            print(f"  [WikiViews] {article}: ok")
        except Exception as e:
            print(f"  [WikiViews] {article}: error – {e}")
        time.sleep(0.5)

    if not daily:
        print("  ⚠ Wikipedia Pageviews → no data collected")
        return False

    # Scale combined raw pageviews to a 0-100 index, matching search_index's range
    series = pd.Series(daily).sort_index()
    spread = series.max() - series.min()
    scaled = (series - series.min()) / spread * 100 if spread > 0 else series * 0

    rows = []
    for loc in LOCATIONS:
        for day, val in scaled.items():
            rows.append({"date": day.strftime("%Y-%m-%d"), "location": loc,
                         "search_index": round(float(val), 2)})

    out_path = out_dir / "search_trends_real.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\n  ✅ Wikipedia Pageviews → saved to {out_path}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 8: Mastodon public hashtag timelines  (FREE, no key/auth for public posts)
# ─────────────────────────────────────────────────────────────────────────────
MASTODON_INSTANCE = "mastodon.social"
MASTODON_HASHTAGS = ["dengue", "influenza", "outbreak", "fever"]
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def collect_mastodon(out_dir: Path) -> int:
    """
    Real public social posts via Mastodon's public hashtag-timeline API --
    no auth needed for public toots, unlike Reddit (ML-training ban, see
    run()'s docstring below) or Twitter/X (no free tier at all). Replaces
    Reddit's role as this project's real social signal.

    Posts aren't geo-tagged, so location is inferred the same way
    collect_toi_rss does it (LOCATION_ALIASES text match, defaulting to the
    "Delhi" bucket if no city is named) -- most posts won't mention a
    specific Indian city, so expect thin, skewed coverage rather than a
    dense city-level signal. Verified reachable from this project's own
    cloud sandbox.
    """
    rows = []
    total_fetched = 0

    for tag in MASTODON_HASHTAGS:
        url = f"https://{MASTODON_INSTANCE}/api/v1/timelines/tag/{tag}"
        try:
            resp = requests.get(url, headers=HEADERS, params={"limit": 40}, timeout=12)
            if resp.status_code != 200:
                print(f"  [Mastodon] #{tag}: HTTP {resp.status_code}")
                continue

            count = 0
            for toot in resp.json():
                text = _HTML_TAG_RE.sub(" ", toot.get("content", "")).strip()
                if not text:
                    continue
                try:
                    pub_dt = datetime.strptime(toot["created_at"][:19], "%Y-%m-%dT%H:%M:%S")
                except Exception:
                    pub_dt = END_DATE
                if pub_dt < START_DATE:
                    continue

                low = text.lower()
                matched_loc = next(
                    (loc for loc, aliases in LOCATION_ALIASES.items()
                     if any(a in low for a in aliases)),
                    "Delhi",   # generic bucket, same convention as collect_toi_rss
                )
                kw_match = DISEASE_RE.search(low)
                kw = kw_match.group(0).lower() if kw_match else tag

                rows.append({
                    "post":             text,
                    "date":             pub_dt.strftime("%Y-%m-%d"),
                    "location":         matched_loc,
                    "disease_keyword":  kw,
                    "source":           "mastodon",
                    "url":              toot.get("url", ""),
                    "is_relevant_label": 1,
                })
                count += 1

            total_fetched += count
            print(f"  [Mastodon] #{tag}: {count} posts")
        except Exception as e:
            print(f"  [Mastodon] #{tag}: error – {e}")
        time.sleep(1)

    if rows:
        out_path = out_dir / "social_mastodon.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\n  ✅ Mastodon → saved {total_fetched} posts to {out_path}")
    else:
        print("  ⚠ Mastodon → no posts collected")
    return total_fetched


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 9: WHO FluNet  (FREE, no key -- real India influenza surveillance)
# ─────────────────────────────────────────────────────────────────────────────
def collect_who_flunet(out_dir: Path) -> int:
    """
    Real WHO FluNet weekly influenza surveillance data for India, via WHO's
    public xmart OData API (free, no key -- verified reachable from this
    project's own sandbox, unlike GDELT/NCDC). Unlike the news/social
    collectors above, this returns real case-like counts (INF_ALL =
    lab-confirmed influenza-positive specimens that week), not just text.

    FluNet reports at COUNTRY level, not per-city, so -- like
    collect_wikipedia_pageviews above -- the same national weekly figure is
    broadcast to all 5 tracked cities: real surveillance data, but coarser
    than true city-level case counts. Saved in the same shape as
    idsp_real_outbreaks.csv so main.py can combine both for
    validation.real_world_corroboration. Deliberately NOT auto-wired into
    training labels -- like idsp_real_outbreaks.csv, this is for validating
    the model against reality, not silently redefining what it's trained on.
    """
    url = "https://xmart-api-public.who.int/FLUMART/VIW_FNT"
    params = {"$filter": "COUNTRY_CODE eq 'IND'", "$orderby": "ISO_WEEKSTARTDATE desc"}
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  [FluNet] HTTP {resp.status_code}")
            return 0
        records = resp.json().get("value", [])
    except Exception as e:
        print(f"  [FluNet] error – {e}")
        return 0

    rows = []
    for rec in records:
        try:
            week_start = datetime.strptime(rec["ISO_WEEKSTARTDATE"][:10], "%Y-%m-%d")
        except Exception:
            continue
        if week_start < START_DATE or week_start > END_DATE:
            continue
        cases = rec.get("INF_ALL")
        if cases is None:
            continue
        for loc in LOCATIONS:
            rows.append({
                "date":         week_start.strftime("%Y-%m-%d"),
                "location":     loc,
                "state":        "",
                "district":     "",
                "disease":      "influenza",
                "cases":        int(cases),
                "deaths":       0,
                "status":       "WHO FluNet sentinel surveillance",
                "report_week":  f"{rec.get('ISO_YEAR')} W{rec.get('ISO_WEEK')}",
                "source_url":   "https://www.who.int/tools/flunet",
            })

    if not rows:
        print("  ⚠ WHO FluNet → no India records in this date window")
        return 0

    out_df = pd.DataFrame(rows).drop_duplicates(subset=["date", "location"])
    out_path = out_dir / "who_flunet_real.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\n  ✅ WHO FluNet → saved {len(out_df)} India records to {out_path}")
    return len(out_df)


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 10: data.gov.in — Year-wise Dengue Cases 2019-2021
#            Resource: 4541b8ec-8b23-4882-b4bc-e7ad6e7a9b4f
#            API key:  set DATA_GOV_IN_KEY env var (free at data.gov.in)
# ─────────────────────────────────────────────────────────────────────────────
_DENGUE_RESOURCE_ID = "4541b8ec-8b23-4882-b4bc-e7ad6e7a9b4f"


def collect_data_gov_in(out_dir: Path, api_key: str = "YOUR_DATA_GOV_IN_KEY",
                         resource_id: str = _DENGUE_RESOURCE_ID) -> int:
    """
    Fetches yearly national dengue case counts from data.gov.in
    (resource 4541b8ec — "Year-wise Dengue Cases Reported 2019-2021").

    Schema returned: {year: int, dengue_cases_reported: int}
    Coverage: national India, yearly, 2019-2021 only.

    Treatment: validation-only, same as who_flunet_real.csv and
    idsp_real_outbreaks.csv — NOT injected into training features because
    (a) it pre-dates our training window (2023+) and (b) it's national-level,
    not city-level. Saved to dengue_yearly_real.csv for corroboration.

    Set the key via: export DATA_GOV_IN_KEY="your-key"
    Free registration at data.gov.in.
    """
    if api_key == "YOUR_DATA_GOV_IN_KEY":
        print("  [data.gov.in] No API key — set DATA_GOV_IN_KEY env var and re-run.")
        return 0

    url = f"https://api.data.gov.in/resource/{resource_id}"
    params = {"api-key": api_key, "format": "json", "limit": 1000}
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=20)
        if resp.status_code != 200:
            print(f"  [data.gov.in] HTTP {resp.status_code}")
            return 0
        data = resp.json()
        records = data.get("records", [])
    except Exception as e:
        print(f"  [data.gov.in] error – {e}")
        return 0

    if not records:
        print("  [data.gov.in] no records returned")
        return 0

    # Normalise to a consistent shape; broadcast national total to all cities
    # (same convention as who_flunet_real.csv) so downstream corroboration can
    # join on location without special-casing this source.
    rows = []
    for rec in records:
        try:
            year = int(rec["year"])
            cases = int(rec["dengue_cases_reported"])
        except (KeyError, ValueError):
            continue
        for loc in LOCATIONS:
            rows.append({
                "date":       f"{year}-01-01",   # annual; Jan 1 is a placeholder
                "location":   loc,
                "disease":    "dengue",
                "cases":      cases,
                "resolution": "yearly_national",
                "source_url": "https://www.data.gov.in/resource/4541b8ec-8b23-4882-b4bc-e7ad6e7a9b4f",
            })

    out_path = out_dir / "dengue_yearly_real.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\n  ✅ data.gov.in dengue → saved {len(records)} year-records "
          f"({len(rows)} rows after city broadcast) to {out_path}")
    print("     Coverage: 2019-2021, national India — validation reference only")
    return len(records)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
def run(
    newsapi_key:          str = "YOUR_NEWSAPI_KEY",
    out_dir:              str = "data/raw_source",
    include_reddit:       bool = False,
    reddit_client_id:     str = "YOUR_REDDIT_CLIENT_ID",
    reddit_client_secret: str = "YOUR_REDDIT_CLIENT_SECRET",
    reddit_user_agent:    str = "outbreak_detector/1.0",
    data_gov_in_api_key:  str = "",
) -> dict:
    """
    Master collection function. Call this to pull all available real data.

    Params (all optional — leave as default to skip that source):
        newsapi_key:            Get free key at https://newsapi.org/register
        include_reddit:         Off by default -- see policy note below.
        reddit_client_id/secret/user_agent:  Only used if include_reddit=True.
        data_gov_in_api_key:    Free key from data.gov.in; defaults to
                                DATA_GOV_IN_KEY env var if not passed.

    Reddit is OFF by default. Reddit's June 2026 Responsible Builder Policy
    explicitly prohibits using Reddit data -- commercial or non-commercial
    -- "to train machine learning or AI models" without express written
    approval (e.g. via the Reddit for Researchers Program). That's exactly
    what this pipeline would do with it, so `collect_reddit()` is kept in
    this file for reference but is no longer called by default. Only pass
    include_reddit=True if you've actually obtained that approval. GDELT and
    Mastodon (below) replace it as this project's real social/event signals
    -- free, no key, and no ML-training restriction found in either's terms.

    Sources NOT included here despite being free, real data in principle
    (re-checked, not just repeated from an earlier finding -- see each note):
      - NCDC India -- ncdc.gov.in itself is still unreachable, but
        ncdc.mohfw.gov.in (a different domain the agency migrated to) now
        loads fine and has a real weekly-bulletin listing page
        (includes/WeeklyOutbreaks.php) with genuine hrefs to
        .../weekly_outbreaks/{year}/week{N}.pdf for 2009-2023. Every single
        one of those PDF links 404s on fetch, though (tested a spread across
        years, not just one) -- the listing page survived the site's domain
        migration but the actual PDF assets didn't. The agency's newer
        surveillance platform, IHIP (ihip.mohfw.gov.in/idsp), loads but is a
        JS-rendered Angular SPA with no discoverable static API, the same
        category of dead end as ProMED-mail below (and plausibly requires
        health-department login for real data regardless). Still not
        implementable without either the PDFs being fixed or a browser
        automation approach this file deliberately doesn't use (see
        ProMED-mail's reasoning).
      - HealthMap -- no self-serve free API endpoint could be found (every
        guessed path 404'd); their real API needs a partner/research
        agreement, not just a URL.
      - ProMED-mail -- promedmail.org is a JS-rendered single-page app with
        no discoverable server-side API; a naive HTML scraper would return
        nothing while looking like it works, which is worse than skipping it.

    Returns a status dict describing which sources succeeded.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Resolve API keys from env vars if not explicitly passed
    if not data_gov_in_api_key:
        data_gov_in_api_key = os.environ.get("DATA_GOV_IN_KEY", "YOUR_DATA_GOV_IN_KEY")

    print(f"\n{'='*60}")
    print(f"Real Data Collector — {START_DATE.date()} → {END_DATE.date()}")
    print(f"{'='*60}\n")

    status = {}

    # ── 1. Google News RSS (always try first — no key needed) ────────────────
    print("► Source 1/10: Google News RSS (no API key required)")
    n = collect_google_news_rss(out_path)
    status["google_news_rss"] = n

    # ── 2. Times of India RSS ────────────────────────────────────────────────
    print("\n► Source 2/10: Times of India RSS (no API key required)")
    n = collect_toi_rss(out_path)
    status["toi_rss"] = n

    # ── 3. NewsAPI ───────────────────────────────────────────────────────────
    print("\n► Source 3/10: NewsAPI.org")
    n = collect_newsapi(newsapi_key, out_path)
    status["newsapi"] = n

    # ── 4. GDELT DOC 2.0 (free, no key, replaces Reddit as 2nd news signal) ──
    print("\n► Source 4/10: GDELT DOC 2.0 (no API key required)")
    n = collect_gdelt(out_path)
    status["gdelt"] = n

    # ── 5. Google Trends (works only from local machine) ─────────────────────
    print("\n► Source 5/10: Google Trends (needs local machine)")
    ok = collect_google_trends(out_path)
    status["google_trends"] = ok

    # ── 5b. Wikipedia Pageviews (fallback search-interest signal if Trends failed) ──
    if not ok:
        print("\n► Source 5b/10: Wikipedia Pageviews (fallback for Google Trends)")
        ok_wiki = collect_wikipedia_pageviews(out_path)
        status["wikipedia_pageviews"] = ok_wiki
    else:
        status["wikipedia_pageviews"] = "skipped_trends_succeeded"

    # ── 6. Reddit (opt-in only — see policy note in the docstring above) ─────
    if include_reddit:
        print("\n► Source 6/10: Reddit PRAW (include_reddit=True was set explicitly)")
        n = collect_reddit(reddit_client_id, reddit_client_secret,
                           reddit_user_agent, out_path)
        status["reddit"] = n
    else:
        print("\n► Source 6/10: Reddit PRAW — SKIPPED by default (policy restricts "
              "training ML models on Reddit data without written approval; "
              "pass include_reddit=True only if you've obtained that approval)")
        status["reddit"] = "skipped_by_policy"

    # ── 7. Mastodon public hashtag timelines (free, no key) ──────────────────
    print("\n► Source 7/10: Mastodon public timelines (no API key required)")
    n = collect_mastodon(out_path)
    status["mastodon"] = n

    # ── 8. WHO FluNet (free, no key -- real India influenza surveillance) ────
    print("\n► Source 8/10: WHO FluNet (no API key required)")
    n = collect_who_flunet(out_path)
    status["who_flunet"] = n

    # ── 9. data.gov.in — yearly dengue (2019-2021, validation only) ──────────
    print("\n► Source 9/10: data.gov.in dengue (validation reference)")
    n = collect_data_gov_in(out_path, data_gov_in_api_key)
    status["data_gov_in"] = n

    # ── 10. NCDC / HealthMap / ProMED — see docstring above for why these ────
    #        aren't implemented (unreachable / no free API / JS-only site).
    print("\n► Source 10/10: NCDC India / HealthMap / ProMED-mail — NOT "
          "implemented (see run()'s docstring for why)")
    status["ncdc_healthmap_promed"] = "not_implemented"

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Collection complete:")
    skipped_statuses = {"skipped_by_policy", "skipped_trends_succeeded", "not_implemented"}
    for src, val in status.items():
        icon = "✅" if val and val not in skipped_statuses else "⚠ "
        print(f"  {icon} {src}: {val}")
    print(f"{'='*60}\n")

    return status


if __name__ == "__main__":
    # ── CONFIGURE API KEYS ───────────────────────────────────────────────────
    # Set keys as env vars — never hardcode them:
    #
    #   export NEWSAPI_KEY="your-key-here"          # newsapi.org (optional)
    #   export DATA_GOV_IN_KEY="your-key-here"      # data.gov.in (optional)
    #   python src/real_data_collector.py
    #
    # Leave unset to still collect from every key-free source (Google News RSS,
    # TOI RSS, GDELT, Wikipedia Pageviews, Mastodon, WHO FluNet).
    # Reddit stays off by default -- see the policy note in run()'s docstring.
    run(
        newsapi_key=os.environ.get("NEWSAPI_KEY", "YOUR_NEWSAPI_KEY"),
        data_gov_in_api_key=os.environ.get("DATA_GOV_IN_KEY", "YOUR_DATA_GOV_IN_KEY"),
    )
