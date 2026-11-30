"""
Mini Project 4 - Expense Assistant (vision + structured output) (intermediate)

Upload a photo of a receipt; the model reads it into structured data, you check it, and it's saved to a
spending tracker with a dashboard.
What it shows:
  * VISION: the image goes to the model before the question                                     - Sessions 11, 25
  * STRUCTURED OUTPUT: the receipt becomes a validated Pydantic object (merchant, date, items...)  - Session 10
  * HUMAN IN THE LOOP: you review and correct before saving - models misread receipts sometimes   - Session 28
  * maths in Python, not in the model: totals and budgets are computed with pandas                - Session 25

Run (from this folder):   python make_sample_receipts.py   (once)   then   streamlit run app.py
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
from typing import Literal
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from llm import PROVIDERS, ask_json, friendly_error, model_name

HERE = pathlib.Path(__file__).parent
CSV = HERE / "expenses.csv"
CATEGORIES = ["Food", "Travel", "Shopping", "Education", "Bills", "Health", "Other"]


# ---------- STEP 1: the shape of one receipt ----------
class Item(BaseModel):
    name: str
    amount: float


class Receipt(BaseModel):
    merchant: str
    date: str = Field(description="Date as YYYY-MM-DD")
    items: list[Item]
    total: float = Field(description="The final amount paid, including tax")
    category: Literal["Food", "Travel", "Shopping", "Education", "Bills", "Health", "Other"]
    readable: bool = Field(description="False if the image is too unclear to read reliably")


st.set_page_config(page_title="Expense Assistant", page_icon="🧾")
st.title("🧾 Expense Assistant")

with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    st.caption(f"Model: `{model_name(provider)}` (it must support images)")
    budget = st.number_input("Monthly budget (Rs)", value=10000, step=500)

samples = sorted((HERE / "sample_receipts").glob("*.png"))
tab_add, tab_dashboard = st.tabs(["➕ Add a receipt", "📊 Dashboard"])

with tab_add:
    upload = st.file_uploader("Receipt photo", type=["png", "jpg", "jpeg", "webp"])
    sample = st.selectbox("...or use a sample", ["(none)"] + [p.name for p in samples]) if samples else "(none)"
    if not samples:
        st.caption("No samples yet: run `python make_sample_receipts.py` in this folder.")
    image, mime = None, "image/png"
    if upload:
        image, mime = upload.getvalue(), upload.type or "image/png"
    elif sample != "(none)":
        image = (HERE / "sample_receipts" / sample).read_bytes()
    if image:
        st.image(image, width=300)
        if st.button("👀 Read this receipt", type="primary"):
            try:
                # STEP 2: image + instruction -> a validated Receipt object
                with st.spinner("Reading the receipt..."):
                    st.session_state.receipt = ask_json(
                        provider, f"Extract this receipt. Choose the category from: {', '.join(CATEGORIES)}. "
                                  "If something is unreadable, set readable to false instead of guessing.",
                        Receipt, image_bytes=image, mime_type=mime)
            except (Exception, SystemExit) as e:
                st.error(friendly_error(e))

    # STEP 3: the human checks and corrects before anything is saved
    if r := st.session_state.get("receipt"):
        if not r.readable:
            st.warning("The model says this image is hard to read. Check every field carefully.")
        st.subheader("Check and correct, then save")
        merchant = st.text_input("Merchant", r.merchant)
        date = st.text_input("Date (YYYY-MM-DD)", r.date)
        category = st.selectbox("Category", CATEGORIES, index=CATEGORIES.index(r.category))
        total = st.number_input("Total (Rs)", value=float(r.total), step=1.0)
        st.dataframe(pd.DataFrame([i.model_dump() for i in r.items]), hide_index=True)
        items_sum = sum(i.amount for i in r.items)
        if abs(items_sum - total) > 1:      # a simple check in code: do the items add up?
            st.info(f"Items add up to Rs {items_sum:,.2f} (the difference is usually tax, tips or a misread).")
        if st.button("💾 Save expense"):
            row = pd.DataFrame([{"date": date, "merchant": merchant, "category": category, "total": total}])
            row.to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
            st.success(f"Saved: {merchant}, Rs {total:,.2f} ({category})")
            del st.session_state["receipt"]

with tab_dashboard:
    # STEP 4: the numbers are computed in Python, never by the model
    if not CSV.exists():
        st.info("No expenses yet. Add a receipt first.")
    else:
        df = pd.read_csv(CSV)
        spent = df["total"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total spent", f"Rs {spent:,.0f}")
        c2.metric("Receipts", len(df))
        c3.metric("Budget left", f"Rs {budget - spent:,.0f}", delta=f"{(budget - spent) / budget:.0%} left")
        if spent > budget:
            st.error("Over budget!")
        st.bar_chart(df.groupby("category")["total"].sum())
        st.dataframe(df, hide_index=True)
        if st.button("🗑️ Delete all expenses"):
            CSV.unlink()
            st.rerun()
