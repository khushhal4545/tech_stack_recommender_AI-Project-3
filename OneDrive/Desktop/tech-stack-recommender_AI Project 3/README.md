# Tech Stack Recommender 🧭

> **DecodeLabs Industrial Training Kit — Artificial Intelligence, Project 3**
> *AI Recommendation Logic: Content-Based Filtering with TF-IDF & Cosine Similarity*

A content-based recommendation engine that maps a user's raw skills and career
interests to the most relevant tech job roles — built using **pure
similarity-matching logic** (no external ML libraries), exactly as required by
the Project 3 brief.

---

## 🎯 Goal

Create a simple recommendation system based on user preferences:

- Take user input (skills/interests)
- Match preferences using logic/similarity (TF-IDF + Cosine Similarity)
- Display ranked, recommended job roles

## 🏗️ How It Works — The IPO Pipeline

This engine follows the **Input → Process → Output** architecture taught in
the training kit:

| Stage | What Happens |
|---|---|
| **Input** | User enters at least 3 skills (e.g. `Python`, `Cloud Computing`, `Automation`) |
| **Process** | Skills and job-role datasets are converted into **TF-IDF weighted vectors** in a shared vocabulary space, then compared using **Cosine Similarity** |
| **Output** | Results are sorted by score and **filtered to the Top-3** matches |

### The 4-Step Ranking Pipeline

1. **Ingestion** — capture the user's skill inputs
2. **Scoring** — compute Cosine Similarity between the user vector and every job role vector
3. **Sorting** — order all roles by descending similarity score
4. **Filtering** — truncate to the Top-N list to avoid choice overload

### Why TF-IDF instead of plain binary vectors?

Simple binary (1/0) overlap treats a generic skill like `python` the same as
a specific one like `kubernetes`. **TF-IDF** fixes this by:

- **Term Frequency (TF):** rewarding skills that appear often for a given role
- **Inverse Document Frequency (IDF):** penalizing skills that appear across
  *every* role (too generic to be useful for matching)

### Why Cosine Similarity instead of Euclidean Distance?

Euclidean distance is sensitive to the *size* of a skill list. Cosine
similarity instead measures the **angle** between vectors — so a user with 3
skills can still score a perfect match against a role with a longer skill
list, as long as their skills point in the same "direction."

```
cos(θ) = (A · B) / (‖A‖ ‖B‖)
```

| Score | Meaning |
|---|---|
| `1.0` | Perfectly aligned — strong match |
| `0.0` | Orthogonal — no shared skills |

---

## 📂 Project Structure

```
tech-stack-recommender/
├── app.py                 # Streamlit web UI (polished, interactive)
├── recommender.py         # Core engine: TF-IDF + Cosine Similarity pipeline
├── raw_skills.csv         # Dataset: job roles mapped to their key skills
├── test_recommender.py    # Unit tests for the math & pipeline
├── requirements.txt       # Dependencies (streamlit + plotly for the UI)
├── README.md
├── LICENSE
└── .gitignore
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+

### Installation
```bash
git clone https://github.com/khushhal4545/tech-stack-recommender.git
cd tech-stack-recommender
pip install -r requirements.txt
```

> The core engine (`recommender.py`) itself needs **zero external
> packages** — it's built entirely on Python's standard library
> (`csv`, `math`, `collections`) to demonstrate the math directly.
> `streamlit` and `plotly` are only required for the optional web UI.

---

##  Option A — Streamlit Web UI (recommended)

A polished, interactive interface with skill pills, a live match-score
chart, and explainable "matched vs. missing skills" breakdowns per role.

```bash
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`. Pick
skills from the dropdown (or type custom ones), set how many
recommendations you want, and click **Generate Recommendations**.

##  Option B — Command-Line Interface

For a quick terminal-based run:

```bash
python3 recommender.py
```

You'll be prompted to enter at least 3 skills:

```
Skill #1: Python
Skill #2: Cloud Computing
Skill #3: Automation
Skill #4: done
```

Example output:

```


1. Cloud Architect
   Match Score: 41.2%  [############]

2. DevOps Engineer
   Match Score: 33.7%  [##########]

3. Data Engineer
   Match Score: 19.85%  [#####]
```

### Run the tests
```bash
python3 -m unittest test_recommender.py -v
```

---

##  Handling the Cold Start Problem

If a user's skills don't overlap with anything in the dataset, their vector
has zero magnitude and can't be mathematically compared — this is the
**Cold Start Problem**. The engine detects this and returns a friendly
fallback message instead of meaningless zero-score results.

Common production bypasses (also discussed in the training kit):
- **Onboarding surveys** to bootstrap an initial profile
- **Trending/popularity fallbacks** until enough data is collected
- **Metadata inference** from demographics or cross-domain behavior

##  Customizing the Dataset

Add or edit rows in `raw_skills.csv` — each row is a job role and a
comma-separated list of its associated skills:

```csv
job_role,skills
Data Scientist,"Python, SQL, Machine Learning, Statistics"
```

The vocabulary and TF-IDF weights are rebuilt automatically from whatever is
in the CSV — no code changes needed.

##  Possible Extensions

- Swap content-based filtering for **collaborative filtering** (compare users
  to other users instead of to item attributes)
- Add a **rating system** so users can refine recommendations over time
- Build a small web UI (Flask/FastAPI) on top of the same `recommend()` function

---

##  License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

##  Acknowledgements

Built as part of the **DecodeLabs Industrial Training Kit (Batch 2026)** —
Artificial Intelligence track, Project 3: AI Recommendation Logic.
