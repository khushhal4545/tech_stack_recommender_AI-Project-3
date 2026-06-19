"""
Tech Stack Recommender Engine
------------------------------
DecodeLabs Industrial Training Kit - AI Project 3

Goal:
    Build a content-based recommendation engine that maps a user's
    raw skills to the most relevant job roles using pure similarity
    logic (TF-IDF weighting + Cosine Similarity).

Pipeline (IPO Model):
    INPUT   -> Capture user skills (min 3 inputs)
    PROCESS -> Vector Mapping (TF-IDF) + Similarity Scoring (Cosine)
    OUTPUT  -> Sorted, filtered Top-N list of job role recommendations

This implementation deliberately avoids high-level ML libraries
(scikit-learn, etc.) to demonstrate the underlying mathematics,
as required by the "pure algorithmic logic" goal of Project 3.
"""

import csv
import math
from collections import Counter




def load_dataset(filepath="raw_skills.csv"):
    """
    Reads job roles and their associated skills from the CSV dataset.

    Returns:
        list of dicts: [{"role": str, "skills": [str, ...]}, ...]
    """
    dataset = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            role = row["job_role"].strip()
            skills = [s.strip().lower() for s in row["skills"].split(",")]
            dataset.append({"role": role, "skills": skills})
    return dataset


def get_user_input(min_inputs=3):
    """
    Captures the user state (Step 1: Ingestion).
    Project 3 requires a MINIMUM of three user inputs to ensure
    sufficient data density for accurate matching.

    Returns:
        list of str: normalized (lowercased) user skill tags
    """
    print("=" * 60)
    print("  DECODELABS TECH STACK RECOMMENDER")
    print("=" * 60)
    print(f"\nEnter at least {min_inputs} of your skills (one per line).")
    print("Type 'done' when finished.\n")

    user_skills = []
    while True:
        skill = input(f"Skill #{len(user_skills) + 1}: ").strip()
        if skill.lower() == "done":
            if len(user_skills) < min_inputs:
                print(f"  -> Need at least {min_inputs} skills. Keep going.")
                continue
            break
        if skill:
            user_skills.append(skill.lower())

    return user_skills



def build_vocabulary(dataset, user_skills):
    """
    Builds the shared vocabulary space. Item features and user
    features MUST map to the exact same vocabulary, or the
    similarity math fails (per the 'language barrier' principle).
    """
    vocab = set(user_skills)
    for item in dataset:
        vocab.update(item["skills"])
    return sorted(vocab)


def compute_tf(skills_list, vocab):
    """
    Term Frequency: how representative a term is of THIS document
    (here, a document = one job role's skill list, or the user profile).

    TF = (count of term t in document) / (total terms in document)
    """
    counts = Counter(skills_list)
    total_terms = len(skills_list) if skills_list else 1
    return {term: counts.get(term, 0) / total_terms for term in vocab}


def compute_idf(dataset, vocab):
    """
    Inverse Document Frequency: penalizes terms that appear in too
    many documents (generic terms like 'git' or 'python' that
    everyone lists), rewarding rare/specific terms.

    IDF = log(total_documents / documents_containing_term)

    The log applies a dampening effect so the penalty scales
    logarithmically rather than linearly.
    """
    total_docs = len(dataset)
    idf = {}
    for term in vocab:
        doc_count = sum(1 for item in dataset if term in item["skills"])
        
        doc_count = max(doc_count, 1)
        idf[term] = math.log(total_docs / doc_count) if total_docs > 0 else 0.0
    return idf


def vectorize(tf_scores, idf_scores, vocab):
    """
    Combines TF and IDF: weight(term) = TF(term) * IDF(term)
    Returns an ordered numerical vector aligned to the vocabulary.
    """
    return [tf_scores[term] * idf_scores[term] for term in vocab]



def dot_product(vec_a, vec_b):
    return sum(a * b for a, b in zip(vec_a, vec_b))


def magnitude(vec):
    return math.sqrt(sum(x ** 2 for x in vec))


def cosine_similarity(vec_a, vec_b):
    """
    cos(theta) = (A . B) / (||A|| * ||B||)

    Measures the ANGLE between two vectors, making it invariant to
    magnitude (unlike Euclidean distance). This means a short user
    profile can still strongly match a role with a longer skill list,
    as long as the *direction* (skill orientation) aligns.

    Score interpretation:
        1  -> perfectly aligned (great match)
        0  -> orthogonal (no shared characteristics)
    """
    mag_a = magnitude(vec_a)
    mag_b = magnitude(vec_b)
    if mag_a == 0 or mag_b == 0:
        return 0.0  
    return dot_product(vec_a, vec_b) / (mag_a * mag_b)



def recommend(user_skills, dataset, top_n=3):
    """
    Runs the full 4-step ranking pipeline:
        1. Ingestion  -> user_skills (already captured)
        2. Scoring    -> cosine similarity for every item
        3. Sorting    -> descending order by score
        4. Filtering  -> truncate to Top-N

    Returns:
        list of (role, score) tuples, highest score first
    """
    vocab = build_vocabulary(dataset, user_skills)
    idf_scores = compute_idf(dataset, vocab)

  
    user_tf = compute_tf(user_skills, vocab)
    user_vector = vectorize(user_tf, idf_scores, vocab)

  
    if magnitude(user_vector) == 0:
        return []

    scored_items = []
    for item in dataset:
        item_tf = compute_tf(item["skills"], vocab)
        item_vector = vectorize(item_tf, idf_scores, vocab)
        score = cosine_similarity(user_vector, item_vector)
        scored_items.append((item["role"], score))

   
    scored_items.sort(key=lambda pair: pair[1], reverse=True)

    
    nonzero_matches = [pair for pair in scored_items if pair[1] > 0]
    return nonzero_matches[:top_n]


def recommend_detailed(user_skills, dataset, top_n=3):
    """
    Same pipeline as recommend(), but returns richer detail per role:
    the similarity score AND which specific skills overlapped between
    the user profile and that role (useful for explainable UI output).

    Returns:
        list of dicts:
        [{"role": str, "score": float, "matched_skills": [str, ...]}, ...]
    """
    user_skill_set = set(user_skills)
    vocab = build_vocabulary(dataset, user_skills)
    idf_scores = compute_idf(dataset, vocab)

    user_tf = compute_tf(user_skills, vocab)
    user_vector = vectorize(user_tf, idf_scores, vocab)

    if magnitude(user_vector) == 0:
        return []

    scored_items = []
    for item in dataset:
        item_tf = compute_tf(item["skills"], vocab)
        item_vector = vectorize(item_tf, idf_scores, vocab)
        score = cosine_similarity(user_vector, item_vector)
        matched = sorted(user_skill_set.intersection(item["skills"]))
        scored_items.append({
            "role": item["role"],
            "score": score,
            "matched_skills": matched,
            "all_skills": item["skills"],
        })

    scored_items.sort(key=lambda d: d["score"], reverse=True)
    nonzero = [d for d in scored_items if d["score"] > 0]
    return nonzero[:top_n]



def display_recommendations(recommendations):
    print("\n" + "=" * 60)
    print("  TOP RECOMMENDED CAREER PATHS")
    print("=" * 60)

    if not recommendations:
        print("\nNo strong matches found (Cold Start: try adding skills")
        print("that overlap with common tech roles like Python, SQL, AWS).")
        return

    for rank, (role, score) in enumerate(recommendations, start=1):
        match_pct = round(score * 100, 2)
        bar = "#" * int(score * 30)
        print(f"\n{rank}. {role}")
        print(f"   Match Score: {match_pct}%  [{bar}]")
    print()



def main():
    dataset = load_dataset("raw_skills.csv")
    user_skills = get_user_input(min_inputs=3)
    recommendations = recommend(user_skills, dataset, top_n=3)
    display_recommendations(recommendations)


if __name__ == "__main__":
    main()
