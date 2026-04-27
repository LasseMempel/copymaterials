import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from rapidfuzz import fuzz
from collections import defaultdict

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

    for inclusion in include:
        label = inclusion[0]
        notation = inclusion[1]
        if notation in termDict:
            termDict[notation]["altLabels"].append(label)
        else:
            termDict[notation] = {"prefLabel": label, "altLabels": []}

    with open('termDict.json', 'w', encoding='utf-8') as fp:
        json.dump(termDict, fp, ensure_ascii=False, indent=2)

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

def loadMaterialsData(category=None):
    """Load materials data from CSV, optionally filtered by category."""
    materials_df = pd.read_csv('materials_data.csv')

    # Filter by year >= 1900
    materials_df = materials_df[materials_df['year'] >= 1900]

    if category:
        materials_df = materials_df[materials_df['materialcategory'] == category]

    print(f"Loaded {len(materials_df)} material entries" + (f" for category {category}" if category else ""))
    return materials_df

# ─── Matching primitives ───────────────────────────────────────────────────────

def scoreMaterial(material_norm, term_norm, term):
    """
    Score a normalized material string against a normalized term using fuzz.ratio
    (order-preserving). Returns score (float in [0,1]) if threshold is cleared,
    else None.

    - Unigram ALL-UPPERCASE terms: case-sensitive, threshold FUZZY_THRESHOLD_ABBREV.
    - Everything else:             lowercased,      threshold FUZZY_THRESHOLD_NORMAL.
    """
    abbrev = isAbbreviation(term)
    threshold = FUZZY_THRESHOLD_ABBREV if abbrev else FUZZY_THRESHOLD_NORMAL

    if abbrev:
        m_cmp = material_norm
        t_cmp = term_norm
    else:
        m_cmp = material_norm.lower()
        t_cmp = term_norm.lower()

    score = fuzz.ratio(t_cmp, m_cmp) / 100.0
    return score if score >= threshold else None

# ─── Material index ────────────────────────────────────────────────────────────

def buildMaterialIndex(materialsDF, allTermList, conceptDict, termDict):
    """
    Build a material index mapping each unique normalized material string to
    its best-matching term.

    Index entry:
        normalized_material_string -> {
            "term":      str | None,   # matched entry from allTermList (original form)
            "canonical": str | None,   # resolved prefLabel (None if ambiguous)
            "score":     float,
            "is_fuzzy":  bool
        }
    """
    # Precompute normalized forms of all terms for comparison
    termNorms = {term: normalizeText(term) for term in allTermList}

    index = {}

    # Get unique materials from the dataset
    unique_materials = materialsDF['material'].unique()

    for material in unique_materials:
        if not material or type(material) != str:
            continue

        material_norm = normalizeText(material)

        # ── Phase 1: exact match ──────────────────────────────────────────────
        exact_term = None
        for term in allTermList:
            term_norm = termNorms[term]
            abbrev = isAbbreviation(term)
            if abbrev:
                match = term_norm == material_norm
            else:
                match = term_norm.lower() == material_norm.lower()
            if match:
                exact_term = term
                break  # unique by definition — no need to continue

        if exact_term is not None:
            concepts = conceptDict.get(exact_term, [])
            canonical = termDict[concepts[0]]["prefLabel"] if len(concepts) == 1 else None
            index[material_norm] = {
                "term": exact_term,
                "canonical": canonical,
                "score": 1.0,
                "is_fuzzy": False,
            }
            continue

        # ── Phase 2: fuzzy match ──────────────────────────────────────────────
        best_term = None
        best_score = -1

        for term in allTermList:
            term_norm = termNorms[term]
            score = scoreMaterial(material_norm, term_norm, term)
            if score is None:
                continue

            if score > best_score:
                best_score = score
                best_term = term
            elif score == best_score:
                # Same score — only warn if genuinely different concepts
                best_concepts = set(conceptDict.get(best_term, []))
                tie_concepts = set(conceptDict.get(term, []))
                if best_concepts.isdisjoint(tie_concepts):
                    print(
                        f"[TIE — DIFFERENT CONCEPTS] material='{material}' "
                        f"matched '{best_term}' {sorted(best_concepts)} "
                        f"and '{term}' {sorted(tie_concepts)} "
                        f"with identical score {round(best_score, 4)}"
                    )
                # else: same concept → silent overwrite

        if best_term is None:
            index[material_norm] = {"term": None, "canonical": None, "score": 0.0, "is_fuzzy": False}
            continue

        concepts = conceptDict.get(best_term, [])
        canonical = termDict[concepts[0]]["prefLabel"] if len(concepts) == 1 else None
        index[material_norm] = {
            "term": best_term,
            "canonical": canonical,
            "score": round(best_score, 4),
            "is_fuzzy": True,
        }

    print(f"Material index built: {len(index)} unique materials")
    return index

# ─── Term counting ─────────────────────────────────────────────────────────────

def createTermCountDict(materialsDF, allTermList, conceptDict, termDict, materialIndex):
    """
    Count term mentions per year using the prebuilt materialIndex.
    """
    termDateCountDict = {}
    fuzzyLog = {}

    for _, row in materialsDF.iterrows():
        material = row['material']
        year = int(row['year'])

        if not material or type(material) != str:
            continue

        material_norm = normalizeText(material)
        entry = materialIndex.get(material_norm)

        if entry is None or entry["term"] is None:
            continue

        # Resolve canonical name
        if entry["canonical"] is not None:
            key = entry["canonical"]
        else:
            concepts = conceptDict.get(entry["term"], [])
            pref_names = [termDict[c]["prefLabel"] for c in concepts if c in termDict]
            key = f"{entry['term']} ({', '.join(pref_names)})" if pref_names else entry["term"]

        # Count the mention
        if key not in termDateCountDict:
            termDateCountDict[key] = {}
        termDateCountDict[key][year] = termDateCountDict[key].get(year, 0) + 1

        # Log fuzzy matches
        if entry["is_fuzzy"]:
            if key not in fuzzyLog:
                fuzzyLog[key] = {}
            if material_norm not in fuzzyLog[key]:
                fuzzyLog[key][material_norm] = [round(entry["score"], 4), 0]
            fuzzyLog[key][material_norm][1] += 1

    fuzzyMatchDict = {
        key: [[w, s, c] for w, (s, c) in variants.items()]
        for key, variants in fuzzyLog.items()
    }

    return termDateCountDict, fuzzyMatchDict

# ─── Plotting ──────────────────────────────────────────────────────────────────

def seabornePlot(df, title, filename, color_palette=None):
    """Generate visualization with category-specific colors."""
    sns.set_theme()
    plt.figure(figsize=(12, 6))

    # Use category-specific color palette (no longer consistent across categories)
    if color_palette:
        sns.lineplot(data=df, x='Jahr', y='Anzahl Erwähnungen', hue='Material', marker='o', palette=color_palette)
    else:
        sns.lineplot(data=df, x='Jahr', y='Anzahl Erwähnungen', hue='Material', marker='o')

    plt.title(title)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved visualization: {filename}")

def convertDict(data, filterCount):
    """Convert term count dictionary to DataFrame."""
    df_list = []
    for substance, year_data in data.items():
        for year, count in year_data.items():
            df_list.append({
                'Material': substance,
                'Jahr': pd.to_datetime(str(year), format='%Y').year,
                'Anzahl Erwähnungen': count,
            })
    df = pd.DataFrame(df_list)
    totals = df.groupby('Material')['Anzahl Erwähnungen'].sum()
    keep = totals[totals > filterCount].index
    return df[df['Material'].isin(keep)]

# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load/build thesaurus
    loadThesaurus()
    termDict, termList, extendedTermList = flattenedThesaurusTerms()

    # Normalize all term strings to clean whitespace
    termList = [normalizeWhitespace(t) for t in termList]
    extendedTermList = [normalizeWhitespace(t) for t in extendedTermList]
    allTermList = sorted(list(set(termList + extendedTermList)))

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

    for exclusion in exclude:
        label = exclusion[0]
        notation = exclusion[1]
        if label in conceptDict:
            if notation in conceptDict[label]:
                conceptDict[label].remove(notation)

    with open('conceptDict.json', 'w', encoding='utf-8') as fp:
        json.dump(conceptDict, fp, ensure_ascii=False, indent=2)

    ambiguousLabels = [l for l in conceptDict if len(conceptDict[l]) > 1]
    print(f"Ambiguous labels ({len(ambiguousLabels)}): {ambiguousLabels}")

    # Load all materials data
    all_materials_df = loadMaterialsData()

    # Build index once across all materials
    materialIndex = buildMaterialIndex(all_materials_df, allTermList, conceptDict, termDict)
    with open('index.json', 'w', encoding='utf-8') as fp:
        json.dump(materialIndex, fp, ensure_ascii=False, indent=2)
    print("Material index written to index.json")

    # Process each category separately
    categories = ["Formmaterial", "Kapselmaterial", "Kopiematerial"]
    all_fuzzy_matches = {}

    for category in categories:
        print(f"\nProcessing category: {category}")

        # Load category-specific data
        category_df = loadMaterialsData(category)

        # Count with material matching
        termDateCountDict, fuzzyMatchDict = createTermCountDict(
            category_df, allTermList, conceptDict, termDict, materialIndex,
        )

        # Merge fuzzy matches
        all_fuzzy_matches.update(fuzzyMatchDict)

        # Convert to DataFrame and filter
        df = convertDict(termDateCountDict, filterCount=10)

        if not df.empty:
            # Generate visualization with category-specific colors
            title = f"{category} usage over time"
            filename = f"visualization_{category.lower()}.png"

            # Create independent color palette for this category
            category_materials = df['Material'].unique()
            # Use a distinct color palette for each category to ensure separable colors
            category_palette = sns.color_palette("husl", n_colors=len(category_materials))

            seabornePlot(df, title, filename, category_palette)
            print(f"Generated {len(df)} data points for {category}")
        else:
            print(f"No data for {category} after filtering")

    # Save combined fuzzy matches
    with open('fuzzyMatches.json', 'w', encoding='utf-8') as fp:
        json.dump(all_fuzzy_matches, fp, ensure_ascii=False, indent=2)
    print("All outputs written.")

# Configuration
include = [
    # ("Kunstharz", "???"),

    # Silikonkautschuke
    ("Wacker 4503", "A44BG6"),
    ("Wacker 533", "A44BG6"),
    ("Wacker 539", "A44BG6"),
    ("Nedsil 20", "A44BG6"),
    ("Nedsil 25", "A44BG6"),
    ("Wacker Elastosil", "A44BG6"),
    ("Nedsil Addition 25", "A44BG6"),
    ("Mold Star 30", "A44BG6"),
    ("Köraform K31", "A44BG6"),
    ("Wacker 3500", "A44BG6"),
    ("Bluesil CATA 6h", "A44BG6"),
    ("Silikonkautschuk RTV M 532", "A44BG6"),
    ("Köraform", "A44BG6"),

    ("Formalose", "A44BG7"),

    # Gips
    ("Hartgips", "Gips"),
    ("Almod", "Gips"),

    # Weitere Palatale
    ("Palatal 927","D39264"),
    ("Palatal P4", "D39264"),
    ("Palatal P4FL", "D39264"),
    ("Palatal P4 FL", "D39264"),

    # artificial notation for different Araldite product
    ("Araldit M CY 212", "D2D672"), 
    ("Araldit XW 396", "D2D672"),

    # Akemi
    ("Akemiausguss", "F8A93F"),

    # Plastogen
    ("Plastogen glasklar", "C4A859"), # Ist das Plastogen G?

    # generic Kunstharz Label
    ("Kunstharz", "F8A93F9"),

    ("Kupfer", "F8A93F0"),

    ("Gießmasse 56", "F8A93F8"), # was ist das?

    # additional Expoxidharz Label
    ("Epoxid", "AF31AG")

    ]
exclude = [
    ("Gips", "C35AG4"), 
    # ("Plastogen G", "C4A859")
    ]
branchNotation = "C364G1" #"A1D125"
main()