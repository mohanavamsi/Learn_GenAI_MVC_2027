# 🧾 Mini Project 4: Expense Assistant

> **Level:** 🟡 Intermediate · **Builds on:** Sessions 10, 11, 25, 28 · **API key:** Gemini or OpenAI (a model that reads images) · **1 request per receipt**

Upload a photo of a receipt. The model reads it into structured data, you check and correct it, and it's saved to
a spending tracker with a dashboard.

## Run it
```bash
cd 3_Python_Programs/mini_projects/04_expense_assistant
python make_sample_receipts.py      # once: creates 3 sample receipts
streamlit run app.py
```
Pick a sample (or upload a photo), click **👀 Read this receipt**, check the fields, then **💾 Save expense**.
Open the **📊 Dashboard** tab to see your spending. The data is stored in `expenses.csv` next to the app.

## How it works
```
photo -> [image + instruction] -> vision model -> Receipt (Pydantic) -> YOU check/correct -> expenses.csv -> pandas -> charts
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Image input | `ask_json(..., image_bytes=...)` in `../llm.py` | 11, 25 |
| Schema with allowed categories | `class Receipt` (`Literal[...]`) | 10 |
| "Say if unreadable" instead of guessing | the `readable` field | 25 |
| Human in the loop before saving | the "Check and correct" form | 28 |
| Maths in Python, not in the model | the dashboard (pandas) and the items-add-up check | 25 |

## Try this
- Photograph a real receipt with your phone and upload it.
- Upload a blurry or cropped photo: does `readable` become false?
- Compare Gemini and OpenAI on the same receipt.

## Make it yours
- Add a "monthly report" button that asks the model to comment on your spending (but compute the numbers first).
- Store expenses in SQLite instead of CSV, then use Mini Project 7 to chat with them.
- Support PDF invoices (send the PDF as a part, as in Session 11).
