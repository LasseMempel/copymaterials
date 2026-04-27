import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from rapidfuzz import fuzz

# ─── Global thresholds ─────────────────────────────────────────────────────────
# fuzz.ratio is used for all terms (order-preserving, no token reordering).
# Thresholds are conservative — any match that clears them is assumed correct.
# ALL-UPPERCASE unigram abbreviations get a stricter threshold.
FUZZY_THRESHOLD_NORMAL = 0.85
FUZZY_THRESHOLD_ABBREV = 0.96


# ─── Normalisation helpers ─────────────────────────────────────────────────────

def normalizeWhitespace(text):
    """Collapse all whitespace runs to a single space and strip ends."""
    return " ".join(text.split())


def normalizeText(text):
    """
    Normalize free-form corpus text for matching:
      - Replace every non-alphanumeric character (incl. punctuation, hyphens,
        dots, special chars) with a space.
      - Collapse resulting whitespace runs to a single space.
    Applied to corpus windows and to dict terms at comparison time.
    Canonical prefLabel forms are preserved separately.
    """
    text = re.sub(r'[^a-zA-ZäöüÄÖÜß0-9]', ' ', text)
    return normalizeWhitespace(text)


def isAbbreviation(term):
    """
    Return True only for unigrams whose letter characters are all uppercase.
    Digits, spaces, and punctuation are not considered.
    Examples: "PUR" → True, "AH 100" → False (bigram), "Palatal" → False.
    """
    if len(term.split()) > 1:
        return False
    letters = [c for c in term if c.isalpha()]
    return len(letters) > 0 and all(c.isupper() for c in letters)


# ─── Term normalisation helpers ────────────────────────────────────────────────

def normalizeTerm(term):
    """
    For multi-token terms, return the first token stripped of non-alpha chars.
    This captures cases like "Material X37" appearing as "Material" in reports.
    Unigrams are returned unchanged (no compound needed).
    """
    tokens = term.split()
    if len(tokens) < 2:
        return "".join([x for x in term if x.isalpha()])
    else:
        return "".join([x for x in tokens[0] if x.isalpha()])


# ─── Thesaurus ─────────────────────────────────────────────────────────────────

def thesRec(termDict, parentId, df):
    children = df.loc[df['broader'] == parentId.strip()]
    for _, row in children.iterrows():
        # Remove bracketed content, then normalize whitespace
        prefLabel = normalizeWhitespace(
            re.sub(r'[\(\[{].*?[\)\]}]', '', row['prefLabel@de'])
        )
        altLabels = []
        if type(row["altLabel@de"]) != float:
            raw = normalizeWhitespace(row["altLabel@de"])
            if "|" in raw:
                altLabels = [normalizeWhitespace(x) for x in raw.split("|")]
            else:
                altLabels = [raw]
        termDict[row['notation']] = {"prefLabel": prefLabel, "altLabels": altLabels}
        termDict = thesRec(termDict, row['notation'], df)
    return termDict

def loadThesaurus():
    if not os.path.exists("thesaurus.csv"):
        thesaurusURL = """https://docs.google.com/spreadsheets/d/e/2PACX-1vSJV7qC1QYCAYghp8SX09EatvnXPurJ9ZMAsGE1iUrPIxL4nLiyXlYBtKBi1Zf1xTG10AXzUp3pZcxx/pub?gid=0&single=true&output=csv"""
        thesaurusDf = pd.read_csv(thesaurusURL)[["notation","prefLabel@de","altLabel@de","broader"]]
        thesaurusDf.to_csv('thesaurus.csv')
    else:
        print("thesaurus.csv already exists")

def flattenedThesaurusTerms():
    thesaurusDf = pd.read_csv('thesaurus.csv')[["notation","prefLabel@de","altLabel@de","broader"]]
    termDict = thesRec({}, branchNotation, thesaurusDf)

    termList = []
    extendedTermList = []
    for concept in termDict:
        termDict[concept]["extendedLabels"] = []
        prefLabel = termDict[concept]["prefLabel"]
        termList.append(prefLabel)
        compound = normalizeTerm(prefLabel)
        if compound != prefLabel:
            termDict[concept]["extendedLabels"].append(compound)
        for altLabel in termDict[concept]["altLabels"]:
            termList.append(altLabel)
            compound = normalizeTerm(altLabel)
            if compound != altLabel:
                termDict[concept]["extendedLabels"].append(compound)
        extendedTermList.extend(termDict[concept]["extendedLabels"])

    return termDict, termList, extendedTermList


# ─── Data loading ──────────────────────────────────────────────────────────────

def getWerkstättenProcesses(werkstätten):
    werkblattCSV = """/home/mempellaenger/repos/Werkblattscience/data/werkblätter/werkblätterBereinigt.csv"""
    werkblattDf = pd.read_csv(werkblattCSV)
    print(f"Total processes: {len(werkblattDf)}")
    werkblattDf = werkblattDf[werkblattDf['Arbeitsstation'].isin(werkstätten)]
    print(f"Filtered processes: {len(werkblattDf)}")
    return werkblattDf


# ─── Matching primitives ───────────────────────────────────────────────────────

def makeNgramWindows(text, n):
    """
    Sliding window of n tokens over text.
    Returns list of (start_token_idx, window_string) tuples.
    Text is assumed to already be normalized via normalizeText().
    """
    tokens = text.split()
    return [(i, " ".join(tokens[i:i + n])) for i in range(len(tokens) - n + 1)]


def scoreWindow(window_norm, term_norm, term):
    """
    Score a normalized window string against a normalized term using fuzz.ratio
    (order-preserving). Returns score (float in [0,1]) if threshold is cleared,
    else None.

    - Unigram ALL-UPPERCASE terms: case-sensitive, threshold FUZZY_THRESHOLD_ABBREV.
    - Everything else:             lowercased,      threshold FUZZY_THRESHOLD_NORMAL.

    Both window_norm and term_norm are already normalized via normalizeText();
    case folding is applied on top here.
    """
    abbrev = isAbbreviation(term)
    threshold = FUZZY_THRESHOLD_ABBREV if abbrev else FUZZY_THRESHOLD_NORMAL

    if abbrev:
        w_cmp = window_norm
        t_cmp = term_norm
    else:
        w_cmp = window_norm.lower()
        t_cmp = term_norm.lower()

    score = fuzz.ratio(t_cmp, w_cmp) / 100.0
    return score if score >= threshold else None


# ─── N-gram index ──────────────────────────────────────────────────────────────

def buildNgramIndex(werkstättenDF, allTermList, conceptDict, termDict):
    """
    Build a corpus-wide index mapping every unique normalized window string to
    its single best-matching term.

    Matching strategy (two-phase, per window):
      Phase 1 — Exact: iterate terms; if normalized window == normalized term
                (case-sensitive for abbreviations, else lowercased), store and
                break immediately. Only one exact match can exist by definition.
      Phase 2 — Fuzzy: only reached if no exact match was found. Iterate all
                terms, keep the highest-scoring match above threshold.
                If two terms with identical top score belong to DIFFERENT
                concepts, log a warning. Same-concept ties are silently
                overwritten (they resolve to the same canonical prefLabel).

    Index entry:
        normalized_window_string -> {
            "term":      str | None,   # matched entry from allTermList (original form)
            "canonical": str | None,   # resolved prefLabel (None if ambiguous)
            "score":     float,
            "is_fuzzy":  bool
        }
    """
    # Precompute normalized forms of all terms for comparison
    termNorms = {term: normalizeText(term) for term in allTermList}
    max_n = max(len(tn.split()) for tn in termNorms.values())
    window_lengths = range(1, max_n + 1)  # 1 … max_n inclusive

    # Collect every unique normalized window string from the corpus
    unique_windows = set()
    for _, row in werkstättenDF.iterrows():
        if type(row["Freitext"]) == float:
            continue
        normalized = normalizeText(row["Freitext"])
        for n in window_lengths:
            for _, w in makeNgramWindows(normalized, n):
                unique_windows.add(w)

    index = {}
    for window in unique_windows:

        # ── Phase 1: exact match ──────────────────────────────────────────────
        exact_term = None
        for term in allTermList:
            term_norm = termNorms[term]
            abbrev    = isAbbreviation(term)
            if abbrev:
                match = term_norm == window
            else:
                match = term_norm.lower() == window.lower()
            if match:
                exact_term = term
                break  # unique by definition — no need to continue

        if exact_term is not None:
            concepts  = conceptDict.get(exact_term, [])
            canonical = termDict[concepts[0]]["prefLabel"] if len(concepts) == 1 else None
            index[window] = {
                "term":      exact_term,
                "canonical": canonical,
                "score":     1.0,
                "is_fuzzy":  False,
            }
            continue

        # ── Phase 2: fuzzy match ──────────────────────────────────────────────
        best_term  = None
        best_score = -1

        for term in allTermList:
            term_norm = termNorms[term]
            score     = scoreWindow(window, term_norm, term)
            if score is None:
                continue

            if score > best_score:
                best_score = score
                best_term  = term
            elif score == best_score:
                # Same score — only warn if genuinely different concepts
                best_concepts = set(conceptDict.get(best_term, []))
                tie_concepts  = set(conceptDict.get(term, []))
                if best_concepts.isdisjoint(tie_concepts):
                    print(
                        f"[TIE — DIFFERENT CONCEPTS] window='{window}' "
                        f"matched '{best_term}' {sorted(best_concepts)} "
                        f"and '{term}' {sorted(tie_concepts)} "
                        f"with identical score {round(best_score, 4)}"
                    )
                # else: same concept → silent overwrite

        if best_term is None:
            index[window] = {"term": None, "canonical": None, "score": 0.0, "is_fuzzy": False}
            continue

        concepts  = conceptDict.get(best_term, [])
        canonical = termDict[concepts[0]]["prefLabel"] if len(concepts) == 1 else None
        index[window] = {
            "term":      best_term,
            "canonical": canonical,
            "score":     round(best_score, 4),
            "is_fuzzy":  True,
        }

    print(f"N-gram index built: {len(index)} unique windows")
    return index


# ─── Term counting ─────────────────────────────────────────────────────────────

def createTermCountDict(werkstättenDF, allTermList, conceptDict, termDict, ngramIndex):
    """
    Count term mentions per year using the prebuilt ngramIndex.

    Per text row:
      1. Normalize the Freitext via normalizeText() — same normalization as
         used when building the index, so window lookups are consistent.
      2. Generate all windows (lengths 1 … max_n) with token-position spans.
      3. Look each window up in ngramIndex; skip if term is None.
      4. Same-start-position longest-match: for each token start position,
         keep only the longest matching span. Matches starting at different
         positions are independent and both survive.
      5. Count surviving matches and log fuzzy hits.
    """
    termNorms = {term: normalizeText(term) for term in allTermList}
    max_n = max(len(tn.split()) for tn in termNorms.values())
    window_lengths = range(1, max_n + 1)  # 1 … max_n inclusive

    termDateCountDict = {}
    fuzzyLog          = {}

    for _, row in werkstättenDF.iterrows():
        if type(row["Freitext"]) == float:
            continue
        freitext = normalizeText(row["Freitext"])

        if type(row["Beginn"]) == float:
            continue
        date = int(row["Beginn"].split("-")[0])
        if date < 1900:
            continue

        # ── Collect resolved matches with token spans ──
        # (start, end_exclusive, window, term, canonical, score, is_fuzzy)
        by_start = {}
        for n in window_lengths:
            for start, window in makeNgramWindows(freitext, n):
                entry = ngramIndex.get(window)
                if entry is None or entry["term"] is None:
                    continue
                span_len = n
                # Keep longest match per start position
                if start not in by_start or span_len > (by_start[start][1] - by_start[start][0]):
                    by_start[start] = (
                        start, start + n,
                        window,
                        entry["term"],
                        entry["canonical"],
                        entry["score"],
                        entry["is_fuzzy"],
                    )

        # ── Count and log ──
        for start, end, window, term, canonical, score, is_fuzzy in by_start.values():
            if canonical is not None:
                key = canonical
            else:
                concepts   = conceptDict.get(term, [])
                pref_names = [termDict[c]["prefLabel"] for c in concepts if c in termDict]
                key        = f"{term} ({', '.join(pref_names)})" if pref_names else term

            if key not in termDateCountDict:
                termDateCountDict[key] = {}
            termDateCountDict[key][date] = termDateCountDict[key].get(date, 0) + 1

            if is_fuzzy:
                if key not in fuzzyLog:
                    fuzzyLog[key] = {}
                if window not in fuzzyLog[key]:
                    fuzzyLog[key][window] = [round(score, 4), 0]
                fuzzyLog[key][window][1] += 1

    fuzzyMatchDict = {
        key: [[w, s, c] for w, (s, c) in variants.items()]
        for key, variants in fuzzyLog.items()
    }

    return termDateCountDict, fuzzyMatchDict


# ─── Plotting ──────────────────────────────────────────────────────────────────

def seabornePlot(df):
    sns.set_theme()
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x='Jahr', y='Anzahl Erwähnungen', hue='Material', marker='o')
    plt.title('Erwähnte Acryl-, Epoxid- und Polyesterharze in den LEIZA Kopiewerkstätten im Laufe der Jahre')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig('copymaterials.png')


def convertDict(data, filterCount):
    df_list = []
    for substance, year_data in data.items():
        for year, count in year_data.items():
            df_list.append({
                'Material':           substance,
                'Jahr':               pd.to_datetime(str(year), format='%Y').year,
                'Anzahl Erwähnungen': count,
            })
    df = pd.DataFrame(df_list)
    totals = df.groupby('Material')['Anzahl Erwähnungen'].sum()
    keep   = totals[totals > filterCount].index
    return df[df['Material'].isin(keep)]


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    loadThesaurus()
    termDict, termList, extendedTermList = flattenedThesaurusTerms()

    # Normalize all term strings to clean whitespace
    termList         = [normalizeWhitespace(t) for t in termList]
    extendedTermList = [normalizeWhitespace(t) for t in extendedTermList]
    allTermList      = sorted(list(set(termList + extendedTermList)))

    # Build conceptDict: term string -> list of concept notation keys
    conceptDict = {}
    for term in allTermList:
        # Skip empty terms
        if not term or term.strip() == "":
            continue
        conceptDict[term] = []
        for concept in termDict:
            if (term in termDict[concept]["extendedLabels"] or
                    term in termDict[concept]["altLabels"] or
                    term == termDict[concept]["prefLabel"]):
                conceptDict[term].append(concept)

    for inclusion in include:
        key = normalizeWhitespace(inclusion[0])
        identifier = inclusion[1]
        if key in conceptDict:
            # Label already exists, add identifier if not already present
            if identifier not in conceptDict[key]:
                conceptDict[key].append(identifier)
        else:
            # Create new key with identifier
            conceptDict[key] = [identifier]

    for exclusion in exclude:
        key = normalizeWhitespace(exclusion[0])
        identifier = exclusion[1]
        if key in conceptDict:
            # Remove specific identifier
            if identifier in conceptDict[key]:
                conceptDict[key].remove(identifier)
                # If no more identifiers left for this key, remove the key
                if not conceptDict[key]:
                    del conceptDict[key]

    with open('conceptDict.json', 'w', encoding='utf-8') as fp:
        json.dump(conceptDict, fp, ensure_ascii=False, indent=2)

    ambiguousLabels = [l for l in conceptDict if len(conceptDict[l]) > 1]
    print(f"Ambiguous labels ({len(ambiguousLabels)}): {ambiguousLabels}")

    werkstätten   = ["Ausformen", "Abformen", "Nachbilden"]
    werkstättenDF = getWerkstättenProcesses(werkstätten)

    # ── Build index once across the full corpus ──
    ngramIndex = buildNgramIndex(werkstättenDF, allTermList, conceptDict, termDict)
    with open('ngramIndex.json', 'w', encoding='utf-8') as fp:
        json.dump(ngramIndex, fp, ensure_ascii=False, indent=2)
    print("N-gram index written to ngramIndex.json")

    # ── Count with same-start-position longest-match filtering ──
    termDateCountDict, fuzzyMatchDict = createTermCountDict(
        werkstättenDF, allTermList, conceptDict, termDict, ngramIndex,
    )

    with open('fuzzyMatches.json', 'w', encoding='utf-8') as fp:
        json.dump(fuzzyMatchDict, fp, ensure_ascii=False, indent=2)
    print("Outputs written.")

    df = convertDict(termDateCountDict, filterCount=15)
    print(df)
    seabornePlot(df)


include        = [("Kunstharz", "AF31AG ")]  # e.g. [("AH 100", "F5G8DB")]
exclude        = []
branchNotation = "B7B8B6"  #"C364G1" #"A1D125"
main()