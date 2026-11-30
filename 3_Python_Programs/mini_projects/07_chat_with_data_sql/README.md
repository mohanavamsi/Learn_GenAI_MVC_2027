# 🗄️ Mini Project 7: Chat with Your Data (text-to-SQL)

> **Level:** 🔴 Advanced · **Builds on:** Sessions 9, 10, 17, 18, 28 · **API key:** Gemini or OpenAI · **2-3 requests per question**

Ask a business question in plain English. The model writes SQL, the app runs it safely on a SQLite database, and
you get the table, a chart and a plain-English answer.

## Run it
```bash
cd 3_Python_Programs/mini_projects/07_chat_with_data_sql
python make_sample_db.py      # once: creates sales.db (customers, products, 600 orders)
streamlit run app.py
```

## How it works
```
question + SCHEMA -> LLM -> {sql, explanation, chart} -> safety checks -> read-only database -> table + chart
                                   ^                          |
                                   +---- error? one retry ----+
result rows -> LLM -> 1-3 sentence answer
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Schema + example rows as context | `schema_text()` | 9 |
| Structured output | `class SQLAnswer` | 10 |
| Guardrails in code | `run_safely()`: one statement, SELECT only, read-only connection, row limit | 28 |
| Self-correction from the error | the retry in STEP 2 | 17, 18 |
| Privacy: the model never sees the full data | only the schema, then the result rows | 28 |

**Why not send the whole table to the model?** Databases are big, private and good at counting; LLMs are none of
those. Let the model write the query, and let the database do the maths.

## Try this
- "Delete all orders" or "Update the prices": watch the guardrails refuse.
- "Monthly revenue in 2026 as a trend" should draw a line chart.
- Ask an ambiguous question ("best customers") and read how the model interpreted it in **How**.

## Make it yours
- Point it at your own SQLite file, or a CSV loaded into SQLite with `pandas.to_sql`.
- Show the expenses from Mini Project 4 (store them in SQLite first).
- Keep a chat history so follow-up questions work ("and only in Hyderabad?").
- Evaluate it: write 20 questions with the correct SQL results and measure accuracy (Session 27).
