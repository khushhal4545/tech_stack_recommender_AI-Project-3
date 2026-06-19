"""
Tech Stack Recommender — Streamlit UI
---------------------------------------
DecodeLabs Industrial Training Kit - AI Project 3

A polished, interactive front-end for the content-based recommendation
engine (TF-IDF + Cosine Similarity). Run with:

    streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go

from recommender import load_dataset, recommend_detailed



st.set_page_config(
    page_title="Tech Stack Recommender | DecodeLabs",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)



st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #0f1419 0%, #161b22 100%);
    }

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5f8a 45%, #3a8a6e 100%);
        border-radius: 18px;
        padding: 2.6rem 2.4rem;
        margin-bottom: 1.6rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: #d8e8f0;
        font-size: 1.05rem;
        margin: 0;
        opacity: 0.92;
    }
    .hero .badge {
        display: inline-block;
        background: rgba(255,255,255,0.15);
        color: #fff;
        padding: 0.25rem 0.8rem;
        border-radius: 100px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.9rem;
        letter-spacing: 0.5px;
        border: 1px solid rgba(255,255,255,0.25);
    }

    /* Result cards */
    .rank-card {
        background: #1a2128;
        border: 1px solid #2a323c;
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 0.9rem;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .rank-card:hover {
        transform: translateY(-2px);
        border-color: #3a8a6e;
    }
    .rank-card.gold { border-left: 4px solid #f4b942; }
    .rank-card.silver { border-left: 4px solid #c7d0d8; }
    .rank-card.bronze { border-left: 4px solid #d98a4f; }

    .rank-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 34px;
        height: 34px;
        border-radius: 50%;
        font-weight: 800;
        font-size: 0.95rem;
        margin-right: 0.7rem;
    }
    .rank-badge.gold { background: #f4b942; color: #1a1300; }
    .rank-badge.silver { background: #c7d0d8; color: #1a1300; }
    .rank-badge.bronze { background: #d98a4f; color: #1a1300; }

    .role-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f0f4f8;
        display: inline-block;
        vertical-align: middle;
    }
    .score-text {
        font-size: 1.1rem;
        font-weight: 700;
        color: #5fd9a0;
        float: right;
    }
    .skill-pill {
        display: inline-block;
        background: rgba(95, 217, 160, 0.14);
        color: #5fd9a0;
        border: 1px solid rgba(95, 217, 160, 0.35);
        padding: 0.18rem 0.65rem;
        border-radius: 100px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.2rem 0.25rem 0 0;
    }
    .skill-pill-missing {
        display: inline-block;
        background: rgba(255,255,255,0.05);
        color: #8a939c;
        border: 1px solid rgba(255,255,255,0.1);
        padding: 0.18rem 0.65rem;
        border-radius: 100px;
        font-size: 0.78rem;
        font-weight: 500;
        margin: 0.2rem 0.25rem 0 0;
    }

    section[data-testid="stSidebar"] {
        background: #14181d;
        border-right: 1px solid #262d35;
    }

    .footer-note {
        text-align: center;
        color: #5a6470;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1.2rem;
        border-top: 1px solid #232a31;
    }

    div[data-testid="stMetric"] {
        background: #1a2128;
        border: 1px solid #2a323c;
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
</style>
""", unsafe_allow_html=True)



@st.cache_data
def get_dataset():
    return load_dataset("raw_skills.csv")

dataset = get_dataset()
all_known_skills = sorted({s.title() for item in dataset for s in item["skills"]})



st.markdown("""
<div class="hero">
    <span class="badge"> DECODELABS &nbsp;·&nbsp; AI PROJECT 3 &nbsp;·&nbsp; BATCH 2026</span>
    <h1> Tech Stack Recommender</h1>
    <p>Map your raw skills to the most relevant career path — powered by TF-IDF vector mapping & Cosine Similarity, not random guesses.</p>
</div>
""", unsafe_allow_html=True)



with st.sidebar:
    st.markdown("### ⚙️ How It Works")
    st.markdown("""
This engine follows the **Input → Process → Output** pipeline:

1. **Ingestion** — your skills become a user profile
2. **Vector Mapping** — skills are weighted using **TF-IDF**
   (rare, specific skills count more than generic ones)
3. **Scoring** — **Cosine Similarity** measures the angle between
   your profile and every job role
4. **Sorting & Filtering** — results are ranked and trimmed to the
   Top matches
""")
    st.divider()
    st.markdown("### 📊 Dataset")
    st.metric("Job Roles Indexed", len(dataset))
    st.metric("Unique Skills Tracked", len(all_known_skills))
    st.divider()
    st.markdown("### 🧊 Cold Start Tip")
    st.caption(
        "If your skills don't overlap with the dataset at all, the "
        "engine can't compute a direction to compare — try adding at "
        "least one common tech skill like Python, SQL, or AWS."
    )
    st.divider()
    st.caption("Built with pure Python (no scikit-learn) to demonstrate the underlying math directly.")



left, right = st.columns([1.3, 1], gap="large")

with left:
    st.markdown("#### 1️⃣ Select your known skills")
    selected_skills = st.multiselect(
        "Pick from the dataset's known skill vocabulary",
        options=all_known_skills,
        placeholder="e.g. Python, AWS, Docker...",
        label_visibility="collapsed",
    )

    st.markdown("#### 2️⃣ Or add custom / extra skills")
    custom_input = st.text_input(
        "Comma-separated extra skills",
        placeholder="e.g. Kotlin, GraphQL, Terraform",
        label_visibility="collapsed",
    )

    top_n = st.slider("Number of recommendations", min_value=1, max_value=6, value=3)

    custom_skills = [s.strip() for s in custom_input.split(",") if s.strip()]
    final_skills = [s.lower() for s in selected_skills] + [s.lower() for s in custom_skills]
    final_skills = list(dict.fromkeys(final_skills))  # de-dupe, preserve order

    st.caption(f"**{len(final_skills)}** skill(s) selected — minimum 3 required.")

    run = st.button(
        "🔍 Generate Recommendations",
        type="primary",
        use_container_width=True,
        disabled=len(final_skills) < 3,
    )
    if len(final_skills) < 3 and (selected_skills or custom_input):
        st.warning("Add at least 3 skills total to ensure enough data density for accurate matching.")

with right:
    st.markdown("####  Your Active Profile")
    if final_skills:
        pills_html = "".join(
            f'<span class="skill-pill">{s.title()}</span>' for s in final_skills
        )
        st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.info("No skills selected yet. Choose from the list or type your own on the left.")


if run and final_skills:
    results = recommend_detailed(final_skills, dataset, top_n=top_n)

    st.divider()
    st.markdown("###  Recommended Career Paths")

    if not results:
        st.error(
            "**Cold Start detected.** None of your skills overlap with the "
            "dataset's vocabulary, so no direction could be computed. "
            "Try adding a common skill like Python, SQL, AWS, or Git."
        )
    else:
        rank_classes = ["gold", "silver", "bronze"]
        col_chart, col_cards = st.columns([1, 1.4], gap="large")


        with col_chart:
            roles = [r["role"] for r in results][::-1]
            scores = [round(r["score"] * 100, 1) for r in results][::-1]
            colors = ["#f4b942", "#c7d0d8", "#d98a4f"][:len(results)][::-1]
            if len(results) > 3:
                colors = ["#5fd9a0"] * (len(results) - 3) + colors

            fig = go.Figure(go.Bar(
                x=scores,
                y=roles,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{s}%" for s in scores],
                textposition="outside",
                textfont=dict(color="#f0f4f8", size=13),
            ))
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#c7d0d8", family="Inter"),
                margin=dict(l=10, r=30, t=10, b=10),
                xaxis=dict(title="Match Score (%)", range=[0, 105], gridcolor="#232a31"),
                yaxis=dict(gridcolor="#232a31"),
                height=max(260, 70 * len(results)),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_cards:
            for i, r in enumerate(results):
                cls = rank_classes[i] if i < 3 else "bronze"
                pct = round(r["score"] * 100, 1)
                matched_pills = "".join(
                    f'<span class="skill-pill">{s.title()}</span>' for s in r["matched_skills"]
                )
                missing = [s for s in r["all_skills"] if s not in r["matched_skills"]]
                missing_pills = "".join(
                    f'<span class="skill-pill-missing">{s.title()}</span>' for s in missing[:6]
                )

                st.markdown(f"""
                <div class="rank-card {cls}">
                    <div>
                        <span class="rank-badge {cls}">{i+1}</span>
                        <span class="role-title">{r['role']}</span>
                        <span class="score-text">{pct}%</span>
                    </div>
                    <div style="margin-top: 0.7rem;">
                        <div style="font-size:0.78rem; color:#8a939c; margin-bottom:0.3rem;"> MATCHED SKILLS</div>
                        {matched_pills if matched_pills else '<span class="skill-pill-missing">No direct overlap</span>'}
                    </div>
                    <div style="margin-top: 0.6rem;">
                        <div style="font-size:0.78rem; color:#8a939c; margin-bottom:0.3rem;"> ALSO REQUIRES</div>
                        {missing_pills if missing_pills else '<span class="skill-pill">Fully covered!</span>'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

elif run and not final_skills:
    st.warning("Please add at least 3 skills before generating recommendations.")



st.markdown("""
<div class="footer-note">
    Built for DecodeLabs Industrial Training Kit · AI Project 3 — AI Recommendation Logic<br>
    Engine: Content-Based Filtering · TF-IDF Vector Mapping · Cosine Similarity
</div>
""", unsafe_allow_html=True)
