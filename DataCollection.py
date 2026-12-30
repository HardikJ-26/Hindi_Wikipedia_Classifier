"""Hindi Wikipedia subject-classification dataset builder (real text only).

Usage:
    python hindi_scraper.py check   # verify root categories exist (run first)
    python hindi_scraper.py build   # scrape, clean, split, audit (resumable)
"""
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict, deque

import pandas as pd
import requests

API_URL = "https://hi.wikipedia.org/w/api.php"
# Wikimedia needs a way to contact you, or it applies a much lower rate limit.
CONTACT = os.environ.get("WIKI_CONTACT", "").strip()
HEADERS = {"User-Agent": f"HindiSubjectClassifierProject/2.2 ({CONTACT})"}

OUTPUT_PATH = r"C:\Users\asus\Downloads\convo ai\convo ai\hindi_wiki_dataset.csv"

# Root names are NOT verified against the live site: `check` does that.
CATEGORIES = {
    "Mathematics": ["श्रेणी:गणित"],
    "Natural Science": ["श्रेणी:भौतिक विज्ञान", "श्रेणी:रसायन विज्ञान", "श्रेणी:जीव विज्ञान"],
    "Economics": ["श्रेणी:अर्थशास्त्र"],
    "History": ["श्रेणी:इतिहास"],
    "Geography": ["श्रेणी:भूगोल"],
    "Politics & Law": ["श्रेणी:राजनीति", "श्रेणी:विधि"],
    "Literature": ["श्रेणी:साहित्य"],
    "Music": ["श्रेणी:संगीत"],
    "Sports": ["श्रेणी:खेल"],
}

NUM_SUBJECTS = len(CATEGORIES)
TOTAL_TARGET = 20000
TARGET_PER_SUBJECT = -(-TOTAL_TARGET // NUM_SUBJECTS)  # 2223 per subject (ceil)
MIN_PER_SUBJECT = 150        # gate

# Search tiers: (category depth, candidate pool, collection buffer).
# A subject moves up a tier only while it is short of TARGET_PER_SUBJECT.
TIERS = [
    (3, 10000, 1.5),
    (4, 20000, 2.0),
    (5, 35000, 2.5),
    (6, 50000, 3.0),
]

MIN_PAGE_BYTES = 2500        # skip stubs before downloading
MIN_SENTENCES, MAX_SENTENCES = 5, 15
SKIP_LEAD = 2                # opening sentences are formulaic
MIN_SENTENCE_CHARS = 25
MIN_DEVANAGARI_RATIO = 0.70
MIN_UNIQUE_TOKEN_RATIO = 0.35
NEAR_DUP_JACCARD = 0.70
EXCLUDE_BIOGRAPHIES = True   # people blur subjects (a king who wrote poetry)
REQUEST_INTERVAL = 1.5
MAX_RETRIES = 8
SEED = 42
CACHE_DIR = "cache"

BAD_SUBCATEGORY_RE = re.compile(r"लोग|व्यक्ति|साँचे|साँचा|आधार$|stub|विकिपीडिया", re.I)
BAD_TITLE_RE = re.compile(r"सूची|बहुविकल्पी")
END_SECTIONS = ("सन्दर्भ", "संदर्भ", "बाहरी कड़ियाँ", "इन्हें भी देखें", "ये भी देखें", "टिप्पणी")
JUNK_RE = re.compile(r"https?://|www\.|विकिपीडिया|श्रेणी:|चित्र:|फ़ाइल:|ISBN|\{|\}|\\displaystyle", re.I)
BIOGRAPHY_RE = re.compile(
    r"(?:उन|इन)(?:का|की) (?:जन्म|मृत्यु|निधन)"
    r"|जन्म[^।]{0,80}(?:हुआ|हुए) (?:था|थे)"
    r"|\(\s*जन्म|जन्म\s*[:：]"
)

_last_request = 0.0


def throttle():
    """Space out every request, retries included."""
    global _last_request
    time.sleep(max(0.0, _last_request + REQUEST_INTERVAL - time.monotonic()))
    _last_request = time.monotonic()


def api_get(session, **params):
    """One API call. Retries transient errors, then raises. Never returns partial data."""
    params.update(action="query", format="json", formatversion=2, maxlag=5)
    last = None
    for attempt in range(MAX_RETRIES):
        backoff = min(2 ** attempt, 60)
        throttle()
        try:
            r = session.get(API_URL, params=params, headers=HEADERS, timeout=(5, 20))
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                wait = r.headers.get("Retry-After", "")
                if wait.isdigit():
                    backoff = int(wait)
            else:
                r.raise_for_status()
                data = r.json()
                if "error" not in data:
                    return data
                last = data["error"].get("info", data["error"].get("code"))
                if data["error"].get("code") not in ("maxlag", "ratelimited"):
                    raise RuntimeError(f"API error: {last}")
        except (requests.ConnectionError, requests.Timeout, ValueError) as e:
            last = str(e)
        print(f"[api_get] {last} (attempt {attempt + 1}/{MAX_RETRIES}, sleep {backoff}s)", flush=True)
        time.sleep(backoff)
    raise RuntimeError(
        f"API failed after {MAX_RETRIES} attempts: {last}. "
        "Progress is cached; wait a few minutes and run again."
    )


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    """Atomic, so Ctrl+C never leaves a half-written cache file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load_existing_dataset(path):
    """Load already-saved rows so a rerun resumes where the CSV left off."""
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"Resuming from existing dataset: {len(df)} rows loaded from {path}")
    return df


def check_categories(session):
    missing = []
    for subject, roots in CATEGORIES.items():
        for root in roots:
            info = api_get(session, prop="categoryinfo", titles=root)["query"]["pages"][0]
            ci = info.get("categoryinfo")
            if ci and (ci["pages"] or ci["subcats"]):
                print(f"OK      {subject:18} {root}: {ci['pages']} pages, {ci['subcats']} subcats")
                continue
            hits = api_get(
                session, list="search", srsearch=root.split(":", 1)[1],
                srnamespace=14, srlimit=5
            )["query"]["search"]
            print(f"MISSING {subject:18} {root}. Similar: {[h['title'] for h in hits]}")
            missing.append(root)
    if missing:
        sys.exit(f"Fix these root categories in CATEGORIES: {missing}")


def category_members(session, category):
    """Saved to disk, so a restart does not list the category again."""
    name = hashlib.md5(category.encode("utf-8")).hexdigest()
    path = os.path.join(CACHE_DIR, "members", f"{name}.json")
    if os.path.exists(path):
        return read_json(path)
    members = list(list_members(session, category))
    write_json(path, members)
    return members


def list_members(session, category):
    cont = {}
    while True:
        data = api_get(
            session, list="categorymembers", cmtitle=category,
            cmtype="page|subcat", cmlimit=500, **cont
        )
        yield from data["query"]["categorymembers"]
        if "continue" not in data:
            return
        cont = data["continue"]


def gather_candidates(session, subject, max_depth, pool_limit):
    """Breadth-first, so shallow (more reliably labelled) pages come first."""
    queue = deque((root, 0) for root in CATEGORIES[subject])
    seen_cats, found = set(), {}
    while queue and len(found) < pool_limit:
        cat, depth = queue.popleft()
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        for m in category_members(session, cat):
            if m["ns"] == 0 and not BAD_TITLE_RE.search(m["title"]):
                found.setdefault(m["pageid"], {"depth": depth, "category": cat})
            elif m["ns"] == 14 and depth < max_depth and not BAD_SUBCATEGORY_RE.search(m["title"]):
                queue.append((m["title"], depth + 1))
    print(f"{subject}: {len(found)} candidates")
    return found


def long_enough(session, ids):
    path = os.path.join(CACHE_DIR, "meta", "lengths.json")
    lengths = read_json(path) if os.path.exists(path) else {}
    todo = [i for i in ids if str(i) not in lengths]
    for i in range(0, len(todo), 50):
        data = api_get(session, prop="info", pageids="|".join(map(str, todo[i:i + 50])))
        lengths.update({str(p["pageid"]): p.get("length", 0) for p in data["query"]["pages"]})
        write_json(path, lengths)
    return {i for i in ids if lengths.get(str(i), 0) >= MIN_PAGE_BYTES}


def fetch_article(session, pageid):
    """One page per request: full-article extracts cannot be batched. Cached on disk."""
    path = os.path.join(CACHE_DIR, f"{pageid}.json")
    if os.path.exists(path):
        return read_json(path)
    return {"title": "", "text": ""}
    page = api_get(
        session, prop="extracts", pageids=pageid, explaintext=1,
        exsectionformat="wiki"
    )["query"]["pages"][0]
    if "extract" not in page:
        raise RuntimeError(f"No extract field returned for page {pageid}")
    article = {"title": page["title"], "text": page["extract"]}
    write_json(path, article)
    return article


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[\u200b-\u200d\ufeff]", "", text)


def tokens(text):
    # Excludes the danda (U+0964/5) so "है।" and "है" match.
    return re.findall(r"[\u0900-\u0963\u0966-\u097Fa-z0-9]+", text.lower())


def devanagari_ratio(s):
    letters = re.findall(r"[A-Za-z\u0900-\u0963\u0971-\u097F]", s)
    return sum(c >= "\u0900" for c in letters) / len(letters) if letters else 0.0


def sentences(raw):
    out = []
    for line in normalize(raw).splitlines():
        line = line.strip()
        if line.startswith("="):
            if line.strip("= ").startswith(END_SECTIONS):
                break
            continue
        for s in re.split(r"(?<=[।?!])\s*", line):
            s = re.sub(r"\[[^\]]*\]", "", s)
            s = re.sub(r"\s+", " ", s).strip()
            # Requiring end punctuation drops list items, captions and table rows.
            if (
                len(s) >= MIN_SENTENCE_CHARS
                and s[-1] in "।?!"
                and not JUNK_RE.search(s)
                and devanagari_ratio(s) >= MIN_DEVANAGARI_RATIO
            ):
                out.append(s)
    return out


def collect(session, tier, existing_ids=None):
    existing_ids = existing_ids or set()
    pools = {s: gather_candidates(session, s, *TIERS[tier[s]][:2]) for s in CATEGORIES}
    owners = Counter(pid for pool in pools.values() for pid in pool)
    rng = random.Random(SEED)
    articles = []
    for subject, pool in pools.items():
        ids = sorted(pid for pid in pool if owners[pid] == 1)
        rng.shuffle(ids)
        # Prioritize already-existing CSV pages first, then shallowest depth
        ids.sort(key=lambda p: (0 if p in existing_ids else 1, pool[p]["depth"]))
        usable = long_enough(session, ids)
        got = 0
        target_cap = TARGET_PER_SUBJECT * TIERS[tier[subject]][2]
        for pid in ids:
            if got >= target_cap:
                break
            if pid not in usable:
                continue
            art = fetch_article(session, pid)
            sents = list(dict.fromkeys(sentences(art["text"])))
            if len(sents) < MIN_SENTENCES:
                continue
            if EXCLUDE_BIOGRAPHIES and BIOGRAPHY_RE.search(" ".join(sents[:2]) + art["text"][:300]):
                continue
            articles.append({
                "page_id": pid,
                "title": art["title"],
                "subject": subject,
                "sents": sents,
                **pool[pid],
            })
            got += 1
            if got % 100 == 0:
                print(f"  {subject}: {got} usable so far", flush=True)
        print(f"{subject}: {got} usable articles", flush=True)
    return articles


def clean_and_dedup(articles, cap_per_subject=None):
    # A sentence found in 2+ articles is removed everywhere: no sentence leaks across splits.
    freq = Counter(s for a in articles for s in a["sents"])
    rows, per_subject = [], Counter()
    shingle_sets = []
    inv_index = defaultdict(list)  # 4-gram shingle -> list of doc indices
    rng = random.Random(SEED)

    for n, a in enumerate(articles):
        if n % 500 == 0:
            print(f"Cleaning and deduplicating: {n}/{len(articles)}", flush=True)
        if cap_per_subject and per_subject[a["subject"]] >= cap_per_subject:
            continue
        unique = [s for s in a["sents"] if freq[s] == 1]
        if len(unique) >= MIN_SENTENCES + SKIP_LEAD:
            unique = unique[SKIP_LEAD:]
        k = min(len(unique), rng.randint(MIN_SENTENCES, MAX_SENTENCES))
        kept = [unique[i] for i in sorted(rng.sample(range(len(unique)), k))]
        text = " ".join(kept)
        toks = tokens(text)
        if len(kept) < MIN_SENTENCES or len(set(toks)) / max(1, len(toks)) < MIN_UNIQUE_TOKEN_RATIO:
            continue

        sh = {tuple(toks[i:i + 4]) for i in range(len(toks) - 3)}
        # Only check candidate docs that share at least one 4-gram shingle
        overlap = Counter()
        for g in sh:
            for doc_idx in inv_index.get(g, ()):
                overlap[doc_idx] += 1
        is_dup = any(
            cnt / max(1, len(sh) + len(shingle_sets[idx]) - cnt) >= NEAR_DUP_JACCARD
            for idx, cnt in overlap.items()
        )
        if is_dup:
            continue

        doc_idx = len(shingle_sets)
        shingle_sets.append(sh)
        for g in sh:
            inv_index[g].append(doc_idx)

        per_subject[a["subject"]] += 1
        rows.append(
            {k: a[k] for k in ("page_id", "title", "subject", "category", "depth")}
            | {"text": text, "sentence_count": len(kept)}
        )
    return pd.DataFrame(rows)


def balance_or_fill(df, total_target=TOTAL_TARGET):
    """Balance equally if possible; otherwise keep all short classes and fill up to total_target."""
    counts = df["subject"].value_counts()
    if len(counts) == NUM_SUBJECTS and counts.min() >= TARGET_PER_SUBJECT:
        out = df.groupby("subject").sample(n=TARGET_PER_SUBJECT, random_state=SEED)
        return out.reset_index(drop=True), True

    # Imbalanced fallback: keep all rows from smaller classes, cap larger classes evenly to reach total_target
    remaining = total_target
    selected = []
    subjects_by_size = counts.sort_values().index.tolist()
    for i, subj in enumerate(subjects_by_size):
        left = len(subjects_by_size) - i
        fair_share = -(-remaining // left)  # ceil division
        g = df[df["subject"] == subj]
        take = min(len(g), fair_share)
        selected.append(g.sample(n=take, random_state=SEED))
        remaining -= take
    out = pd.concat(selected, ignore_index=True)
    is_balanced = (
        out["subject"].nunique() == NUM_SUBJECTS
        and len(set(out["subject"].value_counts())) == 1
    )
    return out, is_balanced


def assign_splits(df):
    """Stratified 70/15/15 by article."""
    rng = random.Random(SEED)
    split = {}
    for _, g in df.groupby("subject"):
        ids = sorted(g["page_id"])
        rng.shuffle(ids)
        a, b = int(0.70 * len(ids)), int(0.85 * len(ids))
        split.update({
            p: "train" if i < a else "val" if i < b else "test"
            for i, p in enumerate(ids)
        })
    return df.assign(split=df["page_id"].map(split))


def audit(df, is_balanced):
    counts = {s: int((df["subject"] == s).sum()) for s in CATEGORIES}
    failures = [
        f"{s}: {n} rows, need {MIN_PER_SUBJECT}"
        for s, n in counts.items() if n < MIN_PER_SUBJECT
    ]
    if df["page_id"].duplicated().any() or df["text"].duplicated().any():
        failures.append("Duplicate page_id or text")
    return {
        "rows": len(df),
        "is_balanced": is_balanced,
        "subject_counts": counts,
        "split_counts": df["split"].value_counts().to_dict(),
        "failures": failures,
    }


def search_until_full(session, existing_ids=None):
    """Widen short subjects tier by tier. Returns the round with the best min class, then largest total."""
    tier = {s: 0 for s in CATEGORIES}
    best, best_score, best_tier = None, None, None
    while True:
        df = clean_and_dedup(collect(session, tier, existing_ids=existing_ids), cap_per_subject=None)
        found = df["subject"].value_counts().to_dict() if len(df) else {}
        counts = {s: found.get(s, 0) for s in CATEGORIES}
        score = (min(counts.values()), sum(counts.values()))
        if best_score is None or score > best_score:
            best, best_score, best_tier = df, score, dict(tier)

        short = [s for s in CATEGORIES if counts[s] < TARGET_PER_SUBJECT]
        widen = [s for s in short if tier[s] + 1 < len(TIERS)]
        if not widen:
            return best, best_tier
        print(f"Short of {TARGET_PER_SUBJECT}: {short}. Searching wider: {widen}")
        for s in widen:
            tier[s] += 1


def build(session):
    os.makedirs(CACHE_DIR, exist_ok=True)
    out_dir = os.path.dirname(OUTPUT_PATH) or "."
    os.makedirs(out_dir, exist_ok=True)

    existing_df = load_existing_dataset(OUTPUT_PATH)
    existing_ids = set(existing_df["page_id"].astype(int)) if not existing_df.empty else set()

    if os.path.exists(OUTPUT_PATH):
        os.replace(OUTPUT_PATH, OUTPUT_PATH.replace(".csv", ".previous.csv"))

    df, tiers_used = search_until_full(session, existing_ids=existing_ids)
    if df.empty:
        sys.exit("No usable rows. Run `check` and inspect the filters.")

    before = df["subject"].value_counts().to_dict()
    df, is_balanced = balance_or_fill(df, total_target=TOTAL_TARGET)
    df = assign_splits(df)

    report = audit(df, is_balanced) | {"counts_before_balancing": before}
    report |= {
        "total_target": TOTAL_TARGET,
        "target_per_subject": TARGET_PER_SUBJECT,
        "achieved_total": len(df),
        "achieved_min_per_subject": min(report["subject_counts"].values()),
        "search_depth_used": {s: TIERS[i][0] for s, i in tiers_used.items()},
    }
    if not is_balanced:
        print(
            f"WARNING: Could not balance at {TARGET_PER_SUBJECT}/subject; "
            f"saved imbalanced dataset ({len(df)} rows)."
        )

    with open(os.path.join(out_dir, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # Manual label check: up to 20 random rows per subject.
    review = pd.concat(
        g.sample(min(20, len(g)), random_state=SEED)
        for _, g in df.groupby("subject")
    )
    review.to_csv(os.path.join(out_dir, "label_review.csv"), index=False, encoding="utf-8-sig")

    target = OUTPUT_PATH.replace(".csv", ".rejected.csv") if report["failures"] else OUTPUT_PATH
    df.to_csv(target, index=False, encoding="utf-8-sig")
    if report["failures"]:
        sys.exit(f"AUDIT FAILED. Data written to {target} for inspection only.")
    print(f"Saved final dataset ({len(df)} rows, balanced={is_balanced}) to {target}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else None
    if mode not in ("check", "build"):
        sys.exit(__doc__)
    if not CONTACT:
        sys.exit("Set WIKI_CONTACT to your email or project URL before running.")
    http = requests.Session()
    check_categories(http)
    if mode == "build":
        build(http)
