title: Advanced Prompting - Few-shot, Chain-of-Thought & Structured Output
module: Module 2 - Large Language Models

# Session Overview

Session 9 gave us the fundamentals. Today we add power tools: **few-shot examples** to show instead of tell, **chain-of-thought and extended thinking** for reasoning-heavy tasks, **prompt chaining** to split complex jobs into reliable steps, and **structured outputs** to get guaranteed JSON your code can use.

## Learning Objectives

- Use zero-shot, one-shot and few-shot prompting appropriately
- Design good examples: diverse, representative, well-formatted
- Apply chain-of-thought prompting and extended thinking
- Break complex tasks into prompt chains
- Produce reliable structured output with JSON schemas and Pydantic
- Use self-consistency and self-critique patterns

## Prerequisites

- Session 9
- `pip install openai google-genai python-dotenv`, `pip install pydantic`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | A logic puzzle the model fails, then solves |
| 05:00 - 15:00 | Few-shot prompting | Choosing and formatting examples |
| 15:00 - 27:00 | Chain-of-thought & thinking | CoT, extended thinking, when to use |
| 27:00 - 35:00 | Prompt chaining & self-critique | Multi-step pipelines |
| 35:00 - 50:00 | Hands-on | Few-shot classifier, thinking, structured JSON extraction |
| 50:00 - 55:00 | Pitfalls | Overfitting to examples, over-thinking, schema issues |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 11 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Here's a puzzle: "A farmer has 17 sheep. All but 9 run away. How many are left?" Quick answers often say 8. The correct answer is 9: "all but 9" means 9 stayed. When we let the model think step by step before answering, accuracy on problems like this jumps. Today we learn how to unlock reasoning, teach with examples, and get perfectly structured data out of LLMs.

# Part 2 - Few-shot Prompting (05:00 - 15:00)

| Technique | Definition | When to use |
|---|---|---|
| Zero-shot | Instructions only | Simple, common tasks |
| One-shot | One example | Show a format quickly |
| Few-shot | 3-5+ examples | Specific style, tricky labels, consistent format |

## Why examples work

Examples communicate format, tone, length and edge-case handling more precisely than any description. This is **in-context learning** (Session 7): the model adapts from the prompt without any training.

## Designing good examples

- **Relevant:** mirror your real inputs.
- **Diverse:** cover different cases, including edge cases, so the model doesn't copy one pattern.
- **Clearly marked:** wrap them in `<example>` tags.
- **Consistent:** the same format in every example.
- **Balanced:** for classification, don't make 4 of 5 examples the same label.

```
Classify each support ticket into: billing, technical, account, other.

<examples>
<example>
<ticket>I was charged twice this month</ticket>
<label>billing</label>
</example>
<example>
<ticket>The app crashes when I upload a photo</ticket>
<label>technical</label>
</example>
<example>
<ticket>How do I change my registered email?</ticket>
<label>account</label>
</example>
<example>
<ticket>Do you have a store in Hyderabad?</ticket>
<label>other</label>
</example>
</examples>

<ticket>My card got declined but money was deducted</ticket>
```

!! Warn about example copying: if all examples are short, outputs become short; if all examples start with "Sure!", outputs will too. Vary everything except what you want consistent.

# Part 3 - Chain-of-Thought & Extended Thinking (15:00 - 27:00)

## Chain-of-thought (CoT)

Asking the model to reason step by step before giving a final answer improves performance on math, logic, multi-step analysis and planning. Each generated reasoning token gives the model more computation before it commits to an answer.

| Level | Prompt addition |
|---|---|
| Basic | "Think step by step before answering." |
| Guided | "First identify the relevant facts, then check each condition, then decide." |
| Structured | "Reason inside `<thinking>` tags, then give the final answer inside `<answer>` tags." |

The structured version lets your code strip out the reasoning and show only the answer.

## Extended thinking (reasoning models)

Modern models can **think natively** before responding. With OpenAI you use a reasoning model and set the reasoning **effort**; with Gemini 2.5 you set a **thinking budget**. The model reasons first (you can request a readable summary), then answers.

- **Use it for:** complex math, coding, multi-step analysis, planning, agentic tasks.
- **Skip it for:** simple lookups, classification, chit-chat. It adds latency and cost.
- **Prompting tip:** with thinking enabled, give high-level guidance ("consider several approaches") instead of a rigid step list; the model's own reasoning is often better than a prescribed one.

## Self-consistency

Generate several reasoning paths (higher temperature) and take the majority answer. It's more expensive but more reliable for high-stakes questions.

# Part 4 - Prompt Chaining & Self-Critique (27:00 - 35:00)

## Prompt chaining

Break a complex task into sequential prompts where each output feeds the next:

```
[1. Extract key facts from contract] -> [2. Identify risks from facts] -> [3. Draft summary email]
```

Benefits:

- Each step is simpler, so accuracy improves.
- You can inspect and debug each step.
- You can use different models per step (cheap model for extraction, strong model for analysis).

## Self-critique (generate, review, refine)

1. Generate a draft.
2. Ask the model to review the draft against explicit criteria.
3. Ask it to rewrite based on the review.

This pattern catches mistakes the first pass missed, especially in code and factual writing.

# Part 5 - Hands-on (35:00 - 50:00)

## Demo 1: Extended thinking

```
# 3_Python_Programs/session_10_advanced_prompting/02_thinking_openai.py
# Gemini version: 02_thinking_gemini.py
from common.config import openai_client, OPENAI_REASONING_MODEL

PUZZLE = ("Three friends split a bill. Asha pays twice what Bala pays. Chitra pays Rs 100 more "
          "than Bala. The total is Rs 1,300. How much does each pay?")

r = openai_client().responses.create(
    model=OPENAI_REASONING_MODEL,
    input=PUZZLE,
    reasoning={"effort": "medium", "summary": "auto"},   # ask for a readable summary of the reasoning
    max_output_tokens=4000,
)
for item in r.output:                                    # output = list of items: reasoning, message...
    if item.type == "reasoning":
        for s in item.summary:
            print("THINKING SUMMARY:\n", s.text[:800], "\n")
print("ANSWER:\n", r.output_text)
print("\nreasoning tokens used:", r.usage.output_tokens_details.reasoning_tokens)
```

Answer: Bala 300, Asha 600, Chitra 400.

## Demo 2: Structured output with a JSON schema

```
# 3_Python_Programs/session_10_advanced_prompting/03_structured_output_openai.py
# Gemini version: 03_structured_output_gemini.py
import json
from pydantic import BaseModel
from common.config import openai_client, OPENAI_MODEL


class Invoice(BaseModel):          # STEP 1: describe the data you want
    vendor: str
    invoice_number: str
    date: str
    total_amount: float
    currency: str
    line_items: list[str]


TEXT = """INVOICE #INV-2291 from Sri Lakshmi Traders, dated 12 Oct 2026.
2 x Office chairs, 1 x Standing desk. Grand total: INR 38,500."""

r = openai_client().responses.parse(          # STEP 2: parse() instead of create()
    model=OPENAI_MODEL,
    input=f"Extract the invoice details.\n<invoice>{TEXT}</invoice>",
    text_format=Invoice,
)
inv = r.output_parsed                          # STEP 3: a real Invoice object
print(inv)
print(json.dumps(inv.model_dump(), indent=2))
print("Total + 18% GST =", round(inv.total_amount * 1.18, 2))   # use it like normal data
```

Structured outputs constrain generation so the response always matches your schema, so your code never crashes on malformed JSON. If your SDK version differs, the same result can be achieved with **tool use** (Session 17): define a tool whose input schema is your Pydantic model.

!! Check the current OpenAI and Gemini docs for the exact structured-output parameters before recording; APIs evolve. The Pydantic + schema pattern stays the same.

## Demo 3: A 3-step prompt chain

```
# 3_Python_Programs/session_10_advanced_prompting/04_prompt_chain_openai.py
# Gemini version: 04_prompt_chain_gemini.py
from common.config import openai_client, OPENAI_MODEL, OPENAI_SMART_MODEL, data_path

client = openai_client()


def step(prompt, model=OPENAI_SMART_MODEL):
    """One link of the chain: one prompt in, one text out."""
    return client.responses.create(model=model, input=prompt, max_output_tokens=800).output_text


article = data_path(__file__, "article.txt").read_text(encoding="utf-8")
# STEP 1 -> STEP 2 -> STEP 3: each step receives the previous output inside tags
facts = step(f"<article>{article}</article>\nList the 5 most important factual claims.")
checks = step(f"<claims>{facts}</claims>\nFor each claim, note what evidence would verify it.")
post = step(f"<claims>{facts}</claims>\nWrite a neutral summary under 280 characters.", model=OPENAI_MODEL)
for title, out in [("1. FACTS", facts), ("2. VERIFICATION", checks), ("3. SUMMARY POST", post)]:
    print(f"\n===== {title} =====\n{out}")
```

# Part 6 - Pitfalls (50:00 - 55:00)

| Pitfall | Fix |
|---|---|
| Model copies examples too literally | More diverse examples; say "these are illustrations, not templates" |
| Label bias from unbalanced examples | Balance classes in examples |
| Thinking on simple tasks | Wasted tokens and latency; enable it only when needed |
| Parsing free-text JSON with regex | Use structured outputs or tool use |
| Very long chains | Errors compound; validate intermediate outputs |
| Reasoning shown to end users | Separate thinking from the final answer with tags or thought summaries |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Few-shot examples show the model exactly what you want; make them diverse and well-tagged.
- Chain-of-thought and extended thinking boost reasoning-heavy tasks.
- Prompt chaining makes complex tasks reliable and debuggable.
- Structured outputs + Pydantic give you guaranteed, validated JSON.
- Self-critique and self-consistency trade extra cost for reliability.

## Quiz

1. When should you prefer few-shot over zero-shot?
2. Why does chain-of-thought improve accuracy?
3. What is prompt chaining and one benefit?
4. Why use structured outputs instead of asking "reply in JSON"?
5. Give one case where you should NOT enable extended thinking.

### Answers

1. When you need a specific format, style or tricky label distinctions that are hard to describe.
2. The model spends more computation (tokens) reasoning before committing to an answer.
3. Splitting a task into sequential prompts; each step is simpler, more accurate and debuggable.
4. Constrained decoding guarantees schema-valid output, so parsing never fails.
5. Simple classification, lookups or casual chat, where it adds cost and latency without benefit.

## Homework

1. Build a few-shot sentiment classifier for product reviews in your language; test on 20 reviews.
2. Extract structured data (name, date, amount) from 5 real receipts or emails using a schema.
3. Build a 3-step chain for a task you do weekly.

## Next session

> Session 11: Working with LLM APIs like a professional: message structure, parameters, streaming, multimodal input, error handling, retries and rate limits. We'll build a robust reusable client. See you on MVC!
