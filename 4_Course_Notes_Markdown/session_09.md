title: Prompt Engineering Fundamentals
module: Module 2 - Large Language Models

# Session Overview

The same model can give a mediocre or an excellent answer depending on how you ask. **Prompt engineering** is the craft of communicating clearly with LLMs. Today we learn the principles that consistently improve results: clarity, context, roles, examples, structure and iteration, and we'll rewrite weak prompts into strong ones live.

## Learning Objectives

- Understand what a prompt is made of (system, user, assistant messages)
- Apply the core principles: be clear, be specific, give context, explain why
- Use roles and system prompts effectively
- Structure prompts with sections and XML tags
- Control output format and length
- Iterate on prompts systematically
- Build a reusable prompt template in Python

## Prerequisites

- Sessions 1 and 8
- `pip install openai google-genai python-dotenv`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Bad prompt vs good prompt, live |
| 05:00 - 15:00 | Anatomy of a prompt | Messages, system prompts, the model's perspective |
| 15:00 - 30:00 | Core principles | Clarity, context, specificity, the "new employee" test |
| 30:00 - 38:00 | Structure & format | XML tags, output formats, length control |
| 38:00 - 50:00 | Hands-on | Rewriting prompts; reusable templates |
| 50:00 - 55:00 | Pitfalls | Common prompt mistakes |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 10 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Let me show you two prompts. Prompt A: "Write about climate change." Prompt B: "You're writing for 15-year-old students in India preparing for a science quiz. Explain three main causes of climate change in under 200 words, with one everyday example for each. End with one quiz question." Same model. Look at the difference! Prompt A gives a generic essay. Prompt B gives exactly what we need. That's prompt engineering, and today you'll master the fundamentals.

# Part 2 - Anatomy of a Prompt (05:00 - 15:00)

## Messages

Modern chat APIs take a list of messages:

| Part | Purpose | Example |
|---|---|---|
| System prompt | Sets the role, rules, context and style for the whole conversation | "You are a patient math tutor for beginners..." |
| User messages | The requests or questions | "Explain derivatives." |
| Assistant messages | The model's previous replies (conversation history) | "A derivative measures..." |

## The model's perspective

> Imagine you hire a brilliant new employee who has read everything ever written, but knows NOTHING about your company, your customers, your goals or your preferences. They can't read your mind. They'll do exactly what your instructions imply. That's an LLM. Every piece of missing context is a guess the model has to make.

**The golden test:** if you showed your prompt to a smart colleague with no background, would they know exactly what to produce? If not, the model won't either.

# Part 3 - Core Principles (15:00 - 30:00)

## 1. Be clear and direct

| Weak | Strong |
|---|---|
| "Can you maybe help with my email?" | "Rewrite the email below to be polite but firm. Keep it under 120 words." |
| "Make it better" | "Improve clarity: shorter sentences, remove jargon, keep all facts." |

## 2. Give context and explain why

Telling the model *why* helps it make good judgment calls.

```
Weak:   NEVER use ellipses.
Strong: Your response will be read aloud by a text-to-speech engine, so never use
        ellipses, because the engine can't pronounce them.
```

With the reason, the model also avoids other things that a TTS engine would struggle with, like emojis or tables.

## 3. Be specific about the output

Specify: audience, length, format, tone, what to include, what to exclude.

```
Summarize the meeting transcript below for the engineering manager.
- Length: 5 bullet points maximum
- Include: decisions made, owners, deadlines
- Exclude: small talk, repeated points
- Tone: neutral and factual
```

## 4. Assign a role

A role focuses vocabulary, depth and perspective.

```
system: You are a senior Python developer conducting a code review. You care about
        correctness first, then readability. Be direct but kind.
```

## 5. Provide the data, clearly separated

Put long documents **before** the question, and separate instructions from data so the model doesn't confuse them.

## 6. Tell the model what to do, not only what not to do

| Weak | Strong |
|---|---|
| "Don't use markdown." | "Write in plain flowing paragraphs." |
| "Don't be too long." | "Answer in 3 sentences." |

## 7. Ask for the hard part explicitly

If you want a thorough or ambitious answer, say so: "Include edge cases and explain trade-offs" or "Go beyond the basics." Modern models follow instructions precisely and won't assume you want extra.

## 8. Allow uncertainty

"If the answer isn't in the document, say 'I don't know.'" This simple line reduces hallucinations significantly.

!! Show a before/after for each principle as split-screen slides. Viewers remember contrasts better than rules.

# Part 4 - Structure & Format (30:00 - 38:00)

## Use XML tags to organize prompts

Tags make long prompts unambiguous. Claude in particular is trained to pay attention to them, and they work well with other models too.

```
<instructions>
Analyze the customer review and classify its sentiment.
</instructions>

<review>
The delivery was late but the product quality is excellent.
</review>

<output_format>
Return the sentiment (positive, negative or mixed) and a one-sentence justification.
</output_format>
```

## Controlling output format

- Request a format explicitly: JSON, table, bullet list, markdown headings, plain prose.
- Show the exact shape you want (a template).
- Match your prompt's style to the desired output style: a prompt written in heavy markdown tends to get markdown back.
- For guaranteed machine-readable output, use **structured outputs / tool use** (Sessions 10 and 17).

## Length control

- Ask for counts: "3 bullet points", "under 100 words", "one paragraph".
- Set `max_tokens` as a hard safety limit, not as a way to shape length (the output gets cut mid-sentence).

# Part 5 - Hands-on (38:00 - 50:00)

## Demo 1: Prompt makeover

```
# 3_Python_Programs/session_09_prompt_engineering/01_prompt_makeover_openai.py
# Gemini version: 01_prompt_makeover_gemini.py
from common.config import openai_client, OPENAI_MODEL

client = openai_client()


def ask(prompt, system=None):
    """Send one prompt (with optional system instructions) and return the text."""
    r = client.responses.create(model=OPENAI_MODEL, input=prompt, instructions=system, max_output_tokens=700)
    return r.output_text


# STEP 1: a vague prompt - the model has to guess everything
BAD = "Write a product description for headphones."

# STEP 2: the same request with a role, context, audience and requirements
GOOD_SYSTEM = "You are an e-commerce copywriter for a premium Indian electronics store."
GOOD = """Write a product description for the listing below.

<product>
Name: MVC SoundPro X2
Type: Wireless over-ear headphones
Features: 40-hour battery, active noise cancellation, 250 g, USB-C fast charging
Price: Rs 7,999
</product>

<audience>College students and young professionals who commute daily.</audience>

<requirements>
- Headline under 10 words
- 3 benefit-focused bullet points (benefits, not just specs)
- A closing line that creates urgency without fake claims
- Total under 120 words
</requirements>"""

# STEP 3: compare the two answers
print("=== BAD PROMPT ===\n", ask(BAD))
print("\n=== GOOD PROMPT ===\n", ask(GOOD, GOOD_SYSTEM))
```

## Demo 2: A reusable prompt template

```
# 3_Python_Programs/session_09_prompt_engineering/02_templates_openai.py  (Gemini version: 02_templates_gemini.py)
from string import Template

SUMMARY = Template("""<document>
$doc
</document>

Summarize the document above for $audience.
Write $n bullet points. Focus on $focus.
If the document doesn't contain enough information, say so.""")

prompt = SUMMARY.substitute(
    doc=open("report.txt").read(),
    audience="a busy CEO",
    n=5,
    focus="risks and decisions needed",
)
print(ask(prompt))
```

Templates turn good prompts into reusable assets. Store them in version control like code.

## Demo 3: Iteration loop

1. Write a first prompt.
2. Run it on **5 different inputs** (not just one).
3. Note failures: wrong format? too long? missing info?
4. Fix the prompt with one targeted change at a time.
5. Re-run on all inputs to make sure nothing else broke.

!! Show a real iteration on camera, including a failed attempt. Watching you debug a prompt teaches more than seeing only the polished final version.

## Using the model to improve prompts

You can ask the model itself: "Here's my prompt and an example of bad output. What's ambiguous in my prompt, and how would you rewrite it?" The OpenAI Playground and Google AI Studio let you test and refine prompts quickly.

# Part 6 - Pitfalls (50:00 - 55:00)

| Mistake | Fix |
|---|---|
| Vague requests | Specify audience, format, length, goal |
| Mixing instructions and data | Use XML tags or clear delimiters |
| Testing on one example | Test on a varied set of inputs |
| Overloading one prompt with many tasks | Split into steps (prompt chaining, Session 10) |
| Shouting rules in capitals ("YOU MUST") | Explain reasons calmly; modern models over-apply shouted rules |
| Contradictory instructions | Review the full prompt; remove conflicts |
| Relying on max_tokens for brevity | Ask for brevity explicitly |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Treat the model like a brilliant new hire with zero context.
- Be clear, specific, give context and explain why.
- Use roles via the system prompt.
- Separate instructions from data with XML tags.
- Say what to do, not only what to avoid.
- Iterate systematically on several inputs.

## Quiz

1. What goes in a system prompt?
2. Why explain the reason behind an instruction?
3. Why are XML tags useful in prompts?
4. Rewrite "Don't write long answers" as a positive instruction.
5. Why shouldn't you use max_tokens to control length?

### Answers

1. The role, rules, context, tone and constraints that apply to the whole conversation.
2. The model can generalize the intent and make better decisions in cases the rule didn't cover.
3. They clearly separate instructions, data and examples, reducing ambiguity.
4. For example: "Answer in at most 3 sentences."
5. It cuts the response off mid-sentence; it's a hard limit, not a style instruction.

## Homework

1. Take three prompts you use often and rewrite them with the principles from today.
2. Create a prompt template for a task in your job and test it on 5 inputs.
3. Post your best before/after prompt in the comments.

## Next session

> Session 10: Advanced prompting. Few-shot examples, chain-of-thought and extended thinking, prompt chaining, and getting reliable structured JSON output. See you on MVC!
