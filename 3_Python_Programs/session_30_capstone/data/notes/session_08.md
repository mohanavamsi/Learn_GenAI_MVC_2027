title: The LLM Landscape - Claude, GPT, Gemini, Llama & Choosing a Model
module: Module 2 - Large Language Models

# Session Overview

There are hundreds of LLMs, and new ones launch every month. Which should you use? Today we tour the major model families, compare open and closed models, learn how to read benchmarks critically, and build a practical decision framework, plus a side-by-side comparison script you can reuse whenever a new model launches.

## Learning Objectives

- Know the major LLM providers and model families and their strengths
- Understand model tiers (large, medium, small) and the cost-quality trade-off
- Compare closed (API) and open-weight models
- Read benchmarks and leaderboards critically
- Choose a model using a structured decision framework
- Compare models side by side with code

## Prerequisites

- Sessions 1 and 7
- An API key from at least one provider; optional: Ollama for local models

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Same prompt, five models, five answers |
| 05:00 - 20:00 | Model families | Closed providers, open-weight families, tiers |
| 20:00 - 28:00 | Open vs closed | Trade-offs, licenses, hosting options |
| 28:00 - 37:00 | Benchmarks | What they measure, how to read them, pitfalls |
| 37:00 - 50:00 | Hands-on | Model comparison harness |
| 50:00 - 55:00 | Decision framework | Choosing a model for real projects |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 9 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! I gave the same tricky prompt to five different AI models: "Write a Python function to merge overlapping intervals and explain its time complexity." Five models, five different answers: different styles, different lengths, and one of them had a bug! Choosing the right model is one of the most important decisions when building AI apps. Let's learn how to choose like a pro.

!! The model market moves fast. Before recording, double-check the latest model names and versions on each provider's website and update the tables if needed.

# Part 2 - Model Families (05:00 - 20:00)

## Closed / proprietary model providers

| Provider | Model family | Known for |
|---|---|---|
| Anthropic | Claude (Opus, Sonnet, Haiku tiers) | Strong coding and agentic work, long context, careful safety approach, reliable instruction following |
| OpenAI | GPT and o-series reasoning models | Pioneered ChatGPT, broad ecosystem, multimodal (image, voice) |
| Google DeepMind | Gemini (Pro, Flash) | Very long context, native multimodality, Google ecosystem integration |
| xAI | Grok | Real-time data from X |
| Others | Amazon Nova, Cohere Command | Enterprise focus, retrieval-optimized models |

## Open-weight model families

| Organization | Family | Notes |
|---|---|---|
| Meta | Llama | Popularized open weights; huge community and fine-tunes |
| Mistral AI | Mistral, Mixtral | European; efficient models; early Mixture-of-Experts |
| Alibaba | Qwen | Strong multilingual and coding models in many sizes |
| DeepSeek | DeepSeek V/R series | Efficient MoE training; open reasoning models |
| Google | Gemma | Small, efficient open models |
| Microsoft | Phi | Small models trained heavily on high-quality/synthetic data |

## Model tiers

Most providers offer tiers. Using Claude as an example:

| Tier | Example | Use when |
|---|---|---|
| Most capable | Claude Opus | Hard reasoning, complex code, long agentic tasks; quality matters most |
| Balanced | Claude Sonnet | Default for most apps; strong quality at moderate cost and speed |
| Fast & cheap | Claude Haiku | High volume, low latency: classification, extraction, routing, sub-agents |

> A practical habit: prototype with the most capable model to prove the task is possible, then try smaller models and keep the cheapest one that still passes your quality bar.

## Key dimensions to compare

- **Quality** on your task (not just leaderboards)
- **Context window** (how much text it can read at once)
- **Latency** (time to first token, tokens per second)
- **Price** (per million input / output tokens)
- **Modalities** (images, PDFs, audio)
- **Features** (tool use, structured output, prompt caching, batch API)
- **Data privacy & compliance** (retention policies, regions, certifications)
- **Reasoning mode** (extended thinking / reasoning effort controls)

# Part 3 - Open vs Closed (20:00 - 28:00)

| Factor | Closed API models | Open-weight models |
|---|---|---|
| Top-end quality | Usually the frontier | Close behind, gap varies over time |
| Setup | API key, minutes | Download weights, need GPUs or a host |
| Cost model | Pay per token | Pay for hardware/hosting; cheap at very high volume |
| Privacy | Data sent to provider (with enterprise agreements) | Can run fully on-premise / offline |
| Customization | Prompting, some fine-tuning | Full fine-tuning, LoRA, model surgery |
| Maintenance | Provider handles upgrades and scaling | You handle everything |

**"Open weights" isn't the same as "open source".** Most releases share weights but not training data or full code, and licenses vary (some restrict commercial use above certain user counts). Always read the license.

## Hosting options

- **Direct API** from the provider
- **Cloud platforms:** Amazon Bedrock, Google Vertex AI, Microsoft Azure AI Foundry (many models, enterprise controls)
- **Inference hosts for open models:** Together, Fireworks, Groq, Hugging Face Inference
- **Self-host:** vLLM, TGI, Ollama, llama.cpp (Session 23)

# Part 4 - Reading Benchmarks (28:00 - 37:00)

| Benchmark | What it measures |
|---|---|
| MMLU / MMLU-Pro | Knowledge across 57+ academic subjects (multiple choice) |
| GPQA | Very hard graduate-level science questions |
| HumanEval / LiveCodeBench | Writing code that passes unit tests |
| SWE-bench Verified | Fixing real GitHub issues in real repositories (agentic coding) |
| MATH / AIME | Competition mathematics |
| Humanity's Last Exam | Extremely difficult expert questions across domains |
| LMArena (Chatbot Arena) | Human preference votes in blind head-to-head chats |
| Terminal-bench, tau-bench | Agentic tasks: tool use, terminal operations, customer-service workflows |

## How to read benchmarks critically

- **Saturation:** when every model scores 90%+, the benchmark no longer differentiates.
- **Contamination:** test questions may have leaked into training data.
- **Prompting differences:** scores depend on few-shot setup, reasoning mode, number of attempts.
- **Task mismatch:** a top math score doesn't guarantee good customer-support emails.
- **Vendor-reported numbers:** check independent evaluations too.

> The best benchmark is YOUR benchmark: 20 to 50 real examples from your use case with known good answers. We'll build proper evaluation suites in Session 27.

# Part 5 - Hands-on: Model Comparison Harness (37:00 - 50:00)

```
# 3_Python_Programs/session_08_llm_landscape/02_compare_providers.py
import os, time
from common.config import OPENAI_MODEL, GEMINI_MODEL, OLLAMA_MODEL

PROMPTS = ["Explain RAG to a beginner in 3 sentences.",
           "Translate to Telugu: 'Learning never stops.'"]


def ask_openai(p):
    from common.config import openai_client
    return openai_client().responses.create(model=OPENAI_MODEL, input=p, max_output_tokens=300).output_text


def ask_gemini(p):
    from common.config import gemini_client, gemini_config
    return gemini_client().models.generate_content(model=GEMINI_MODEL, contents=p,
                                                   config=gemini_config(max_output_tokens=300)).text


def ask_ollama(p):
    import ollama
    return ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": p}])["message"]["content"]


PROVIDERS = {}
if os.getenv("OPENAI_API_KEY"): PROVIDERS[f"OpenAI {OPENAI_MODEL}"] = ask_openai
if os.getenv("GEMINI_API_KEY"): PROVIDERS[f"Gemini {GEMINI_MODEL}"] = ask_gemini
PROVIDERS[f"Ollama {OLLAMA_MODEL}"] = ask_ollama

for p in PROMPTS:
    print("=" * 80, "\nPROMPT:", p)
    for name, fn in PROVIDERS.items():
        t0 = time.time()
        try:
            ans = fn(p)
            print(f"\n--- {name} ({time.time() - t0:.1f}s)\n{ans[:400]}")
        except Exception as e:                          # missing key, network, Ollama not running...
            print(f"\n--- {name}: skipped ({type(e).__name__}: {str(e)[:80]})")
```

## Add an open model through Ollama

```
# pip install ollama ; then in a terminal: ollama pull llama3.2
import ollama
r = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": PROMPTS[1]}])   # the Telugu prompt
print(r["message"]["content"])
```

## Add cost estimation

```
# Fill in from each provider's pricing page (USD per million tokens)
PRICES = {}   # e.g. {"gpt-4.1-mini": (input_price, output_price)}  <- fill in yourself

def cost(model, input_tokens, output_tokens):
    if model not in PRICES:                       # no price filled in yet -> no cost shown
        return None
    pin, pout = PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1e6
```

!! Have viewers fill in the prices themselves from the official pricing pages. Prices change often, and checking the source is a good habit.

## What to discuss on camera

- Do the smaller models get the bat-and-ball question right (answer: $0.05)?
- Is the extra quality of the biggest model worth its latency and price for each prompt?
- Which answers would you actually ship to users?

# Part 6 - Decision Framework (50:00 - 55:00)

1. **Define the task and quality bar.** What does "good" look like? Collect 20+ test examples.
2. **Check hard constraints.** Data must stay on-prem? Need image input? Max latency? Budget per request?
3. **Shortlist 3 models** across tiers and providers.
4. **Run your evals.** Measure quality, latency, cost.
5. **Pick the cheapest model that passes.** Consider routing: a small model for easy requests, a large one for hard requests.
6. **Re-evaluate regularly.** New models launch constantly; your eval suite makes switching easy.

| Use case | Typical choice |
|---|---|
| Coding agent, complex reasoning | Top-tier model |
| Customer-support chatbot with RAG | Balanced tier |
| Classifying 1M tickets | Small/fast tier or a fine-tuned open model |
| Offline / air-gapped environment | Open-weight model self-hosted |
| Mobile / on-device | Small open model (1-4B parameters), quantized |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Major closed providers: Anthropic (Claude), OpenAI (GPT), Google (Gemini). Major open families: Llama, Mistral, Qwen, DeepSeek, Gemma.
- Pick tiers by task difficulty; prototype big, then downsize.
- Open weights give control and privacy; closed APIs give convenience and often top quality.
- Benchmarks are signals, not verdicts. Build your own eval set.

## Quiz

1. Name two advantages of open-weight models.
2. What does SWE-bench measure?
3. Why might a high MMLU score not matter for your app?
4. What's the "prototype big, then downsize" strategy?
5. What is model routing?

### Answers

1. Privacy (run locally) and full customization (fine-tuning); also no per-token API fees.
2. Ability to resolve real GitHub issues in real codebases.
3. It measures academic multiple-choice knowledge, which may not reflect your task.
4. Prove the task works with the best model, then test cheaper models and keep the cheapest one that meets the bar.
5. Sending each request to a model chosen by difficulty or type, to balance quality and cost.

## Homework

1. Run `02_compare_providers.py` with three prompts from your own work.
2. Create a spreadsheet comparing 5 models: context window, price, modalities, license.
3. Write 10 test questions with ideal answers for a use case you care about. You'll reuse them in Session 27.

## Next session

> Session 9: Prompt engineering fundamentals. The single highest-leverage skill in GenAI: how to write clear instructions, use system prompts, give context and examples, and structure prompts so the model nails it every time. See you on MVC!
