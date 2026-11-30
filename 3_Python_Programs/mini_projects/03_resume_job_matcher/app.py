"""
Mini Project 3 - Resume <-> Job Matcher (beginner)

Paste a resume and a job description; get a match score, matched and missing skills, and concrete advice.
What it shows:
  * STRUCTURED OUTPUT: the model fills a Pydantic schema, so the app can show metrics and lists, not a wall of text
  * a clear RUBRIC in the prompt makes scores consistent and explainable                        - Sessions 9, 27
  * a second, plain-text call that USES the structured result (tailor a summary for this job)  - Session 10 chaining
Fairness note: the prompt tells the model to ignore name, gender, age and location (Session 28).

Run (from this folder):   streamlit run app.py
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import streamlit as st
from pydantic import BaseModel, Field
from llm import PROVIDERS, ask, ask_json, friendly_error, model_name

HERE = pathlib.Path(__file__).parent


# ---------- STEP 1: describe the result we want (the schema) ----------
class MatchReport(BaseModel):
    score: int = Field(description="Overall match from 0 to 100, following the rubric")
    verdict: str = Field(description="One sentence: strong match, partial match or weak match, and why")
    matched_skills: list[str] = Field(description="Job requirements the resume clearly shows")
    missing_skills: list[str] = Field(description="Must-have or nice-to-have requirements not shown in the resume")
    strengths: list[str] = Field(description="2-3 things that make this candidate stand out for THIS job")
    suggestions: list[str] = Field(description="3 concrete, honest ways to improve the resume for this job")


RUBRIC = """Score the resume against the job description with this rubric:
- 60 points: must-have requirements (split evenly; partial evidence earns partial points)
- 25 points: nice-to-have requirements
- 15 points: evidence quality (numbers, real projects, recent experience)
Judge only skills and experience. Ignore name, gender, age, photo and location.
Never invent experience the resume doesn't show; suggestions must be things the candidate can honestly add."""

st.set_page_config(page_title="Resume Matcher", page_icon="🧾", layout="wide")
st.title("🧾 Resume ↔ Job Matcher")

with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    st.caption(f"Model: `{model_name(provider)}`")
    if st.button("📄 Load the sample resume and job"):
        st.session_state.resume = (HERE / "samples" / "resume.txt").read_text(encoding="utf-8")
        st.session_state.job = (HERE / "samples" / "job_description.txt").read_text(encoding="utf-8")
    with st.expander("See the scoring rubric"):
        st.write(RUBRIC)

left, right = st.columns(2)
resume = left.text_area("Resume", key="resume", height=320, placeholder="Paste a resume here...")
job = right.text_area("Job description", key="job", height=320, placeholder="Paste a job description here...")

if st.button("🔍 Match", type="primary", disabled=not (resume.strip() and job.strip())):
    try:
        # STEP 2: one structured call: resume + job + rubric -> MatchReport
        with st.spinner("Comparing..."):
            report = ask_json(provider, f"<rubric>{RUBRIC}</rubric>\n<job>{job}</job>\n<resume>{resume}</resume>\n"
                                        "Evaluate this resume for this job.", MatchReport)
        st.session_state.report = report
    except (Exception, SystemExit) as e:
        st.error(friendly_error(e))

# STEP 3: show the result as a dashboard, not a paragraph
if report := st.session_state.get("report"):
    c1, c2 = st.columns([1, 3])
    c1.metric("Match score", f"{report.score}/100")
    c1.progress(min(max(report.score, 0), 100) / 100)
    c2.info(report.verdict)
    a, b = st.columns(2)
    a.subheader("✅ Matched")
    a.write("\n".join(f"- {s}" for s in report.matched_skills) or "-")
    b.subheader("❌ Missing")
    b.write("\n".join(f"- {s}" for s in report.missing_skills) or "-")
    st.subheader("💪 Strengths")
    st.write("\n".join(f"- {s}" for s in report.strengths))
    st.subheader("🛠️ How to improve the resume for this job")
    st.write("\n".join(f"- {s}" for s in report.suggestions))

    # STEP 4: chain a second call that uses the first result (Session 10)
    if st.button("✍️ Write a tailored 3-line summary for this job"):
        try:
            summary = ask(provider, f"<resume>{resume}</resume>\n<job>{job}</job>\n"
                                    f"<matched>{', '.join(report.matched_skills)}</matched>\n"
                                    "Write a 3-line professional summary for this resume, tailored to this job. "
                                    "Use only facts from the resume.")
            st.success(summary)
        except (Exception, SystemExit) as e:
            st.error(friendly_error(e))
