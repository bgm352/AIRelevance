# Passage Relevance & AEO/GEO Gap Analyzer

A lightweight Python and Streamlit prototype for evaluating **passage-level search relevance**, **audience intent alignment**, and **competitor content gaps** across traditional search and AI answer engines (ChatGPT, Perplexity, Gemini, and Google AI Overviews).

## Why I Built This
Modern search engines and LLM answer engines retrieve and cite specific content chunks rather than scoring pages solely as flat documents—especially in healthcare and regulated industries where patient intent, insurance specificity, and clinical accuracy matter. This tool benchmarks how strongly a page's passages align with a target query and audience context relative to top-ranking competitors.

## Workflow
1. **Query & Audience Framing:** Combine target search queries with specific patient or user context (e.g., insurance coverage, condition-specific intent).
2. **Passage Extraction & Scoring (No API Key Required):** Extracts clean body passages (`35–200` words) from your URL and competitor URLs, scoring each chunk using TF-IDF n-gram cosine similarity and query-term coverage.
3. **Competitor Gap Comparison:** Ranks top passages side-by-side so content and SEO teams can spot missing subtopics or weak sections.
4. **Optional Editorial Recommendations:** Uses an optional OpenAI API key to suggest concise, compliance-aware revisions for low-scoring passages without introducing unverified claims.

## Tech Stack
- **Python** (`pandas`, `scikit-learn`, `beautifulsoup4`, `requests`)
- **Streamlit** (interactive UI and one-click sample dataset mode)
- **OpenAI API** (optional Step 3 editorial drafting)

## Quick Start
```bash
pip install streamlit pandas scikit-learn beautifulsoup4 requests openai
streamlit run app.py
