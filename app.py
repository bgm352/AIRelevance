import io
import re
from typing import List, Dict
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

# --- Header & Framing ---
st.title("Passage Relevance & AEO/GEO Gap Analyzer")
st.markdown(
    """
    Evaluate how well page passages align with **search query intent**, **audience context**, 
    and **competitor coverage** for modern search and AI answer engine retrieval.
    """
)

with st.expander("How Passage Scoring Works (Methodology)", expanded=False):
    st.markdown(
        """
        1. **Passage Extraction:** Parses clean `<p>` and `<li>` blocks (35–180 words) to mirror chunk-level retrieval used by search engines and LLM answer engines.
        2. **Intent & Audience Alignment:** Scores each passage against the target query plus patient/audience context using TF-IDF cosine similarity and exact key-term overlap.
        3. **Competitor Gap Detection:** Compares your top-scoring passages against competing URLs to surface missing subtopics or low-coverage passages.
        4. **Optional Draft Suggestions:** If an OpenAI API key is provided, generates compliance-aware editorial recommendations for weak passages without altering clinical facts.
        """
    )

# --- Sample Data Helper ---
SAMPLE_CSV_TEXT = """query,your_url,competitor_urls
"how to find a therapist covered by insurance","https://headway.co/resources/how-to-find-a-therapist-covered-by-insurance","https://www.psychologytoday.com/us/basics/therapy/how-to-find-a-therapist,https://www.nami.org/your-journey/individuals-with-mental-illness/finding-a-mental-health-professional/"
"therapy for anxiety covered by Aetna","https://headway.co/providers/anxiety/aetna","https://www.zocdoc.com/therapists/aetna,https://www.betterhelp.com/advice/therapy/does-insurance-cover-therapy/"
"""

# --- Sidebar Inputs ---
st.sidebar.header("Configuration")
use_sample = st.sidebar.button("Load Sample Healthcare Dataset")

if "demo_loaded" not in st.session_state:
    st.session_state.demo_loaded = False
if use_sample:
    st.session_state.demo_loaded = True

default_query = (
    "how to find a therapist covered by insurance"
    if st.session_state.demo_loaded
    else ""
)
default_audience = (
    "adults seeking in-network mental health care, cost-conscious patients"
    if st.session_state.demo_loaded
    else ""
)

target_query = st.text_input(
    "Target Query",
    value=default_query,
    placeholder="e.g., how to find a therapist covered by insurance",
)

patient_context = st.text_input(
    "Audience / Patient Context (Optional)",
    value=default_audience,
    placeholder="e.g., adults with anxiety, uninsured or in-network patients",
)

uploaded_file = st.file_uploader(
    "Upload CSV with Ranking URLs (columns: query, your_url, competitor_urls)",
    type=["csv"],
)

st.download_button(
    label="Download Sample CSV Template",
    data=SAMPLE_CSV_TEXT,
    file_name="sample_urls.csv",
    mime="text/csv",
)

openai_api_key = st.sidebar.text_input(
    "OpenAI API Key (Optional — for Step 3 Draft Suggestions)",
    type="password",
    help="Steps 1 and 2 run locally without an API key.",
)

# --- Extraction & Scoring Functions ---
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


@st.cache_data(ttl=3600, show_spinner=False)
def extract_passages(url: str) -> List[str]:
    try:
        resp = requests.get(url.strip(), headers=HEADERS, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        passages = []
        for el in soup.find_all(["p", "li"]):
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            word_count = len(text.split())
            if 35 <= word_count <= 200:
                passages.append(text)
        return passages[:40]
    except Exception as exc:
        return [f"[Fetch error for {url}: {exc}]"]


def score_passages(
    passages: List[str], query: str, audience: str, source_label: str, url: str
) -> List[Dict]:
    valid_passages = [p for p in passages if not p.startswith("[Fetch error")]
    if not valid_passages:
        return []

    combined_intent = f"{query} {audience}".strip()
    corpus = [combined_intent] + valid_passages
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    query_terms = set(re.findall(r"\b\w+\b", combined_intent.lower()))
    rows = []
    for passage, sim in zip(valid_passages, similarities):
        passage_terms = set(re.findall(r"\b\w+\b", passage.lower()))
        overlap = len(query_terms & passage_terms) / max(len(query_terms), 1)
        composite = round((0.7 * float(sim) + 0.3 * overlap) * 100, 1)
        rows.append(
            {
                "Source": source_label,
                "URL": url,
                "Relevance Score": composite,
                "Semantic Similarity": round(float(sim) * 100, 1),
                "Term Coverage %": round(overlap * 100, 1),
                "Word Count": len(passage.split()),
                "Passage": passage,
            }
        )
    return rows


# --- Execution ---
df_input = None
if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)
elif st.session_state.demo_loaded:
    df_input = pd.read_csv(io.StringIO(SAMPLE_CSV_TEXT))

if df_input is not None:
    st.subheader("1. Input URL Set")
    st.dataframe(df_input, use_container_width=True)

    selected_row = df_input.iloc[0]
    active_query = target_query.strip() or str(selected_row["query"])
    your_url = str(selected_row["your_url"]).strip()
    comp_urls = [
        u.strip()
        for u in str(selected_row["competitor_urls"]).split(",")
        if u.strip()
    ]

    if st.button("Run Passage Extraction & Scoring", type="primary"):
        with st.spinner("Extracting and scoring passages..."):
            all_rows = []
            your_passages = extract_passages(your_url)
            all_rows.extend(
                score_passages(
                    your_passages, active_query, patient_context, "Your Page", your_url
                )
            )
            for idx, c_url in enumerate(comp_urls, start=1):
                c_passages = extract_passages(c_url)
                all_rows.extend(
                    score_passages(
                        c_passages,
                        active_query,
                        patient_context,
                        f"Competitor {idx}",
                        c_url,
                    )
                )

        if not all_rows:
            st.warning(
                "No extractable passages were returned (some sites block automated requests). Try another URL set."
            )
        else:
            results_df = pd.DataFrame(all_rows).sort_values(
                by="Relevance Score", ascending=False
            )
            st.session_state["results_df"] = results_df
            st.session_state["active_query"] = active_query

if "results_df" in st.session_state:
    results_df = st.session_state["results_df"]
    st.subheader("2. Passage-Level Relevance Benchmark")

    summary = (
        results_df.groupby("Source", as_index=False)
        .agg(
            Passages_Analyzed=("Passage", "count"),
            Avg_Score=("Relevance Score", "mean"),
            Top_Passage_Score=("Relevance Score", "max"),
        )
        .round(1)
    )
    st.dataframe(summary, use_container_width=True)

    st.markdown("**Top Ranked Passages Across Your Page vs. Competitors**")
    st.dataframe(results_df, use_container_width=True)

    # --- Optional Step 3: Compliance-Aware Draft Recommendations ---
    st.subheader("3. Editorial Gap Recommendations (Optional)")
    your_rows = results_df[results_df["Source"] == "Your Page"].sort_values(
        by="Relevance Score", ascending=True
    )
    if your_rows.empty:
        st.info("No passages extracted from Your Page to evaluate.")
    else:
        weakest_passage = your_rows.iloc[0]["Passage"]
        st.caption(
            f"Lowest-scoring passage on your page (Score: {your_rows.iloc[0]['Relevance Score']}):"
        )
        st.info(weakest_passage)

        if not openai_api_key:
            st.caption(
                "Enter an OpenAI API key in the sidebar to generate a compliance-aware editorial revision for this passage."
            )
        elif st.button("Generate Editorial Improvement Suggestion"):
            from openai import OpenAI

            client = OpenAI(api_key=openai_api_key)
            prompt = (
                f"You are a senior healthcare SEO and AEO strategist. Improve the clarity and query alignment "
                f"of the following passage for the query '{st.session_state['active_query']}' "
                f"and audience '{patient_context}'. Keep all medical/insurance facts strictly accurate, "
                f"avoid marketing hype or unverified claims, and keep it concise (60-110 words).\n\n"
                f"Original passage:\n{weakest_passage}"
            )
            with st.spinner("Generating editorial draft..."):
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                )
            st.success("Suggested Revision (for editorial/clinical review):")
            st.write(response.choices[0].message.content)

