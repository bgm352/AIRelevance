import re
from typing import Dict, List
import pandas as pd
import requests
from bs4 import BeautifulSoup
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Passage Relevance & AEO/GEO Gap Analyzer",
    page_icon="🔍",
    layout="wide",
)

# --- Pre-Loaded Scenarios (Instant First-Load Experience) ---
SCENARIOS = {
    "Mental Health & Insurance Coverage (Demo)": {
        "query": "how to find a therapist covered by insurance",
        "audience": "adults seeking in-network mental health care, cost-conscious patients",
        "your_url": "https://example.org/your-site/find-in-network-therapist",
        "competitor_urls": [
            "https://example.org/competitor-1/therapy-insurance-guide",
            "https://example.org/competitor-2/mental-health-coverage-steps",
        ],
        "gap_summary": "Missing concrete step-by-step insurance verification details and out-of-pocket cost examples found in top competitor passages.",
        "rows": [
            {
                "Source": "Competitor 1",
                "URL": "https://example.org/competitor-1/therapy-insurance-guide",
                "Relevance Score": 86.4,
                "Semantic Similarity": 88.0,
                "Term Coverage %": 82.5,
                "Word Count": 94,
                "Passage": (
                    "Start by checking your health plan's member portal or calling the behavioral health number "
                    "on your insurance card to confirm in-network therapists, copay amounts, and whether you need "
                    "a referral or prior authorization before your first session."
                ),
            },
            {
                "Source": "Competitor 2",
                "URL": "https://example.org/competitor-2/mental-health-coverage-steps",
                "Relevance Score": 81.2,
                "Semantic Similarity": 83.5,
                "Term Coverage %": 75.8,
                "Word Count": 88,
                "Passage": (
                    "Filtering provider directories by accepted insurance plans, specialty, and telehealth or in-person "
                    "availability helps narrow down licensed clinicians while clarifying deductible and out-of-pocket costs."
                ),
            },
            {
                "Source": "Your Page",
                "URL": "https://example.org/your-site/find-in-network-therapist",
                "Relevance Score": 76.5,
                "Semantic Similarity": 79.0,
                "Term Coverage %": 70.6,
                "Word Count": 82,
                "Passage": (
                    "Finding the right therapist takes time, and looking at coverage early can help you understand "
                    "your options before booking care for anxiety, stress, or ongoing emotional support."
                ),
            },
            {
                "Source": "Your Page",
                "URL": "https://example.org/your-site/find-in-network-therapist",
                "Relevance Score": 54.8,
                "Semantic Similarity": 58.2,
                "Term Coverage %": 46.7,
                "Word Count": 76,
                "Passage": (
                    "Many people feel overwhelmed when starting out, so focusing on comfort with your clinician "
                    "and clear communication is an important part of building a steady care routine."
                ),
            },
        ],
        "sample_rewrite": (
            "To find a therapist covered by your insurance, check your plan's online provider directory or call "
            "the behavioral health number on your card to verify in-network status, copay or deductible rules, "
            "and session availability for your needs before scheduling an initial visit."
        ),
    },
    "Condition & Treatment Guide (Demo)": {
        "query": "adult asthma treatment options and action plan",
        "audience": "adults managing asthma, newly diagnosed or uninsured patients",
        "your_url": "https://example.org/your-site/adult-asthma-management",
        "competitor_urls": [
            "https://example.org/competitor-1/asthma-control-guide",
        ],
        "gap_summary": "Add clearer distinction between quick-relief inhalers and daily controller plans, plus low-cost care options.",
        "rows": [
            {
                "Source": "Competitor 1",
                "URL": "https://example.org/competitor-1/asthma-control-guide",
                "Relevance Score": 84.0,
                "Semantic Similarity": 85.4,
                "Term Coverage %": 80.8,
                "Word Count": 91,
                "Passage": (
                    "Effective adult asthma care typically pairs a written asthma action plan with quick-relief "
                    "bronchodilators for sudden symptoms and daily controller therapy when symptoms occur frequently."
                ),
            },
            {
                "Source": "Your Page",
                "URL": "https://example.org/your-site/adult-asthma-management",
                "Relevance Score": 69.3,
                "Semantic Similarity": 72.1,
                "Term Coverage %": 62.8,
                "Word Count": 79,
                "Passage": (
                    "Tracking triggers like allergens, cold air, and exercise helps adults recognize early warning "
                    "signs and follow up consistently with a healthcare provider."
                ),
            },
        ],
        "sample_rewrite": (
            "Adult asthma management usually combines a written action plan, quick-relief inhalers for flare-ups, "
            "and daily controller medications when needed, alongside trigger tracking and regular check-ins with a clinician."
        ),
    },
}

# --- Header & Executive Summary ---
st.title("Passage Relevance & AEO/GEO Gap Analyzer")
st.info(
    "**Why this matters:** Search engines and AI answer engines (ChatGPT, Perplexity, Gemini, Google AI Overviews) "
    "retrieve and cite *specific passages* rather than whole pages. This tool benchmarks passage-level alignment "
    "against a target query, audience context, and competing pages to pinpoint content gaps fast."
)

with st.expander("How Passage Scoring Works (Methodology)", expanded=False):
    st.markdown(
        """
        1. **Passage Chunking:** Splits body paragraphs and list items (`35–200` words) to mirror passage-level retrieval.
        2. **Query & Audience Scoring:** Combines TF-IDF n-gram cosine similarity and exact keyword/entity coverage against your target query and audience context (`0–100` scale).
        3. **Competitor Gap Analysis:** Compares your top passages against competing pages to flag missing specifics or weak sections.
        4. **Optional Editorial Drafts:** If you add an OpenAI API key in the sidebar, generates a concise, compliance-aware revision for your weakest passage.
        """
    )

# --- Sidebar Controls ---
st.sidebar.header("Scenario & Live URLs")
mode = st.sidebar.radio(
    "Data Source",
    ["Pre-Loaded Sample (Instant)", "Live URLs / Custom CSV"],
    index=0,
)
openai_api_key = st.sidebar.text_input(
    "OpenAI API Key (Optional)",
    type="password",
    help="Not required for scoring or demo mode; only used if you click Generate Draft Suggestion.",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


@st.cache_data(ttl=3600, show_spinner=False)
def extract_passages(url: str) -> List[str]:
    resp = requests.get(url.strip(), headers=HEADERS, timeout=10)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    passages = []
    for el in soup.find_all(["p", "li"]):
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        wc = len(text.split())
        if 35 <= wc <= 200:
            passages.append(text)
    return passages[:35]


def score_passages(
    passages: List[str], query: str, audience: str, source_label: str, url: str
) -> List[Dict]:
    if not passages:
        return []
    intent_text = f"{query} {audience}".strip()
    corpus = [intent_text] + passages
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform(corpus)
    sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
    terms = set(re.findall(r"\b\w+\b", intent_text.lower()))
    out = []
    for text, sim in zip(passages, sims):
        p_terms = set(re.findall(r"\b\w+\b", text.lower()))
        overlap = len(terms & p_terms) / max(len(terms), 1)
        score = round((0.7 * float(sim) + 0.3 * overlap) * 100, 1)
        out.append(
            {
                "Source": source_label,
                "URL": url,
                "Relevance Score": score,
                "Semantic Similarity": round(float(sim) * 100, 1),
                "Term Coverage %": round(overlap * 100, 1),
                "Word Count": len(text.split()),
                "Passage": text,
            }
        )
    return out


# --- Active Dataset Resolution ---
if mode == "Pre-Loaded Sample (Instant)":
    selected_name = st.selectbox("Choose a Sample Scenario", list(SCENARIOS.keys()))
    sc = SCENARIOS[selected_name]
    active_query = sc["query"]
    active_audience = sc["audience"]
    gap_note = sc["gap_summary"]
    sample_rewrite = sc["sample_rewrite"]
    results_df = pd.DataFrame(sc["rows"]).sort_values(
        by="Relevance Score", ascending=False
    )
    st.caption(f"**Target Query:** `{active_query}`  |  **Audience:** {active_audience}")
else:
    active_query = st.text_input(
        "Target Query",
        placeholder="e.g., how to find a therapist covered by insurance",
    )
    active_audience = st.text_input(
        "Audience / Patient Context (Optional)",
        placeholder="e.g., adults seeking in-network mental health care",
    )
    your_url_input = st.text_input("Your Page URL", placeholder="https://...")
    comp_urls_input = st.text_area(
        "Competitor URLs (one per line)",
        placeholder="https://competitor1.com/article\nhttps://competitor2.com/article",
    )
    uploaded_csv = st.file_uploader(
        "Or Upload CSV (columns: query, your_url, competitor_urls)", type=["csv"]
    )
    gap_note = "Compare top-scoring competitor passages against your lowest-scoring sections to spot missing details."
    sample_rewrite = None

    if uploaded_csv is not None:
        df_csv = pd.read_csv(uploaded_csv)
        if not df_csv.empty:
            first = df_csv.iloc[0]
            active_query = active_query.strip() or str(first.get("query", "")).strip()
            your_url_input = str(first.get("your_url", "")).strip()
            comp_urls_input = str(first.get("competitor_urls", "")).replace(",", "\n")

    if st.button("Analyze Live URLs", type="primary"):
        comp_list = [u.strip() for u in comp_urls_input.splitlines() if u.strip()]
        rows = []
        try:
            with st.spinner("Fetching and scoring passages..."):
                if your_url_input.strip():
                    p_yours = extract_passages(your_url_input.strip())
                    rows.extend(
                        score_passages(
                            p_yours,
                            active_query,
                            active_audience,
                            "Your Page",
                            your_url_input.strip(),
                        )
                    )
                for i, cu in enumerate(comp_list, start=1):
                    p_comp = extract_passages(cu)
                    rows.extend(
                        score_passages(
                            p_comp,
                            active_query,
                            active_audience,
                            f"Competitor {i}",
                            cu,
                        )
                    )
        except Exception as exc:
            st.error(f"Could not fetch one or more URLs: {exc}")

        if rows:
            st.session_state["live_df"] = pd.DataFrame(rows).sort_values(
                by="Relevance Score", ascending=False
            )
            st.session_state["live_query"] = active_query

    results_df = st.session_state.get("live_df", pd.DataFrame())
    if not results_df.empty and "live_query" in st.session_state:
        active_query = st.session_state["live_query"]

# --- Plain-English Summary Cards & Results ---
if not results_df.empty:
    your_df = results_df[results_df["Source"] == "Your Page"]
    comp_df = results_df[results_df["Source"] != "Your Page"]

    your_top = f"{your_df['Relevance Score'].max():.1f}/100" if not your_df.empty else "—"
    comp_avg = f"{comp_df['Relevance Score'].mean():.1f}/100" if not comp_df.empty else "—"
    below_70 = int((your_df["Relevance Score"] < 70).sum()) if not your_df.empty else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Your Top Passage Score", your_top)
    c2.metric("Competitor Avg Score", comp_avg)
    c3.metric("Your Passages Under 70", below_70)

    st.markdown(f"**Key Takeaway:** {gap_note}")

    st.subheader("Passage Benchmark Table")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    if not your_df.empty:
        weakest = your_df.sort_values(by="Relevance Score", ascending=True).iloc[0]
        st.subheader("Weakest Passage & Next Step")
        st.warning(f"**Current Passage (Score {weakest['Relevance Score']}):** {weakest['Passage']}")

        if sample_rewrite and not openai_api_key:
            st.success(f"**Example Stronger Revision (Demo):** {sample_rewrite}")
        elif openai_api_key and st.button("Generate Editorial Revision"):
            from openai import OpenAI

            client = OpenAI(api_key=openai_api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Improve this passage for query '{active_query}' and audience '{active_audience}'. "
                            f"Keep facts accurate, avoid hype or unverified claims, and stay 60-100 words:\n\n{weakest['Passage']}"
                        ),
                    }
                ],
            )
            st.success(f"**Suggested Revision:** {resp.choices[0].message.content}")
        elif not openai_api_key:
            st.caption("Add an OpenAI API key in the sidebar to generate a custom revision for live URLs.")

