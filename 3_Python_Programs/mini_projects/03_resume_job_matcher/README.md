# 🧾 Mini Project 3: Resume ↔ Job Matcher

> **Level:** 🟢 Beginner · **Builds on:** Sessions 9, 10, 27, 28 · **API key:** Gemini or OpenAI · **1-2 requests per match**

Paste a resume and a job description, and get a match score, matched and missing skills, strengths, and concrete
suggestions. Then generate a summary tailored to the job.

## Run it
```bash
cd 3_Python_Programs/mini_projects/03_resume_job_matcher
streamlit run app.py
```
Click **📄 Load the sample resume and job** in the sidebar, then **🔍 Match**.

## How it works
```
resume + job + rubric -> LLM -> MatchReport (Pydantic) -> metrics, lists and progress bar in the UI
                                     \-> second call: a tailored summary using the matched skills
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Structured output with a schema | `class MatchReport`, `ask_json(...)` | 10 |
| A rubric for consistent scores | `RUBRIC` | 9, 27 |
| Data in XML-style tags | `<job>`, `<resume>` | 9 |
| Prompt chaining | the "tailored summary" button | 10 |
| Fairness | "Ignore name, gender, age..." in the rubric | 28 |

## Try this
- Run **Match** twice. How stable is the score? Then remove the rubric from the prompt and compare.
- Swap the resume's name for another and check the score doesn't change (a counterfactual bias test, Session 28).
- Delete the "PROJECTS" section from the sample resume and see which skills move to "Missing".

## Make it yours
- Upload PDFs instead of pasting text (`pypdf`, as in Session 14).
- Rank several resumes against one job and show a leaderboard.
- Add a "cover letter" button, chaining one more call.
