title: What is Generative AI? History, Landscape & Course Roadmap
module: Module 1 - Foundations

# Session Overview

Welcome to the first session of **Learning Generative AI in 30 Sessions** on the MVC channel. This session sets up everything that follows. By the end of the hour you will be able to explain what Generative AI is, how we got here, what kinds of models exist, and how the next 29 sessions fit together.

## Learning Objectives

- Define Generative AI and contrast it with traditional (discriminative) AI
- Walk through the key milestones from rule-based systems to today's frontier models
- Name the main families of generative models: text, image, audio, video, code
- Understand at a high level how a large language model produces text
- Make your first API call to a large language model
- Know the 30-session roadmap and how to get the most out of this course

## Prerequisites

- Curiosity. No AI background is required.
- Basic Python is helpful for the demo (variables, functions, pip install)
- A laptop with Python 3.10+ installed

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook & Introduction | Live "wow" demo, why GenAI matters now |
| 05:00 - 15:00 | What is Generative AI? | Definitions, generative vs discriminative |
| 15:00 - 25:00 | A Short History | From ELIZA to Transformers to frontier models |
| 25:00 - 35:00 | The GenAI Landscape | Modalities, model families, companies, open vs closed |
| 35:00 - 50:00 | Hands-on Demo | Set up Python, first LLM API call, play with temperature |
| 50:00 - 55:00 | Use Cases & Pitfalls | Where it shines, where it fails |
| 55:00 - 60:00 | Recap, Quiz & Roadmap | 5 quiz questions, homework, preview of Session 2 |

---

# Part 1 - Hook & Introduction (00:00 - 05:00)

> Hi everyone, welcome to MVC! I'm Mohana Vamsi Chidipilli, and today we're starting a brand new series: Learning Generative AI in 30 Sessions. Thirty sessions, one hour each, and by the end you'll go from "what is an LLM?" to building, evaluating and deploying your own GenAI applications. // Let me start with a quick demo. I'm going to ask an AI model to write a short poem about learning, explain a Python bug, and summarize a news article, all in under a minute. Watch... // Everything you just saw was *generated*. Nobody wrote that poem before. That is what this course is about: how machines learned to create, and how you can build with them.

## Why Generative AI matters right now

- **It's a general-purpose technology.** Like electricity or the internet, it touches every industry: software, healthcare, law, education, marketing, finance.
- **The barrier to entry has collapsed.** Ten years ago building an AI system needed a PhD team and millions of data points. Today a single developer can build a useful AI app in an afternoon with an API key.
- **Job market impact.** "AI Engineer" is one of the fastest-growing job titles. Every software role increasingly expects GenAI literacy.
- **It's still early.** Best practices are still being written. Learning now puts you ahead.

!! Tell viewers to keep a notebook (digital or paper) for the whole series. Each session ends with homework, and doing it is what turns watching into skill.

# Part 2 - What is Generative AI? (05:00 - 15:00)

## A simple definition

**Generative AI** is a branch of artificial intelligence focused on models that **create new content** (text, images, audio, video, code, 3D shapes, molecules) that resembles the data they were trained on.

The key word is *create*. A generative model learns the patterns and structure of its training data so well that it can produce new examples that follow those patterns but never existed before.

## Discriminative vs Generative models

Traditional machine learning was mostly **discriminative**: given an input, predict a label.

| | Discriminative AI | Generative AI |
|---|---|---|
| Core question | "What is this?" | "What could this be / what comes next?" |
| Learns | The boundary between classes, P(label given input) | The distribution of data itself, P(data) |
| Example task | Is this email spam? Is this a cat or a dog? | Write an email. Draw a cat. |
| Output | A label, a number | New content |
| Examples | Logistic regression, spam filter, image classifier | GPT, Claude, Stable Diffusion, Suno |

> Here's an analogy I love. A discriminative model is like an art critic: show them a painting and they'll tell you "that's a Van Gogh." A generative model is like an art student who studied thousands of Van Goghs and can now paint a brand new one in his style.

## The core idea: learning a probability distribution

Every generative model, at heart, learns a probability distribution over data. For text, the question becomes: *given the words so far, what is the probability of each possible next word?*

If you can answer that question well, you can generate text: pick a likely next word, add it, and repeat. This simple loop, called **autoregressive generation**, is the engine behind ChatGPT, Claude, Gemini and every other modern chatbot.

```
Prompt:  "The capital of France is"
Model's next-token probabilities:
   " Paris"     0.92
   " a"         0.03
   " located"   0.02
   " the"       0.01
   ...
Pick " Paris" -> new text: "The capital of France is Paris"
Repeat for the next token...
```

## Key vocabulary for this course

| Term | Meaning |
|---|---|
| Model | A mathematical function with learned parameters that maps inputs to outputs |
| Parameters / weights | The numbers a model learns during training (modern LLMs have billions) |
| Training | Adjusting parameters so the model's predictions match the data |
| Inference | Using a trained model to produce outputs |
| Token | A chunk of text (word or word-piece) that a language model reads and writes |
| Prompt | The input text you give a generative model |
| LLM | Large Language Model: a huge neural network trained to predict text |
| Foundation model | A large model trained on broad data that can be adapted to many tasks |
| Multimodal | A model that handles more than one type of data (e.g. text + images) |
| Hallucination | When a model generates confident but false information |

# Part 3 - A Short History of Generative AI (15:00 - 25:00)

> Generative AI did not appear overnight in 2022. It's the result of about seventy years of ideas, failures and breakthroughs. Let's walk the timeline quickly. You don't need to memorize dates, but knowing the story helps you understand *why* today's models look the way they do.

## Timeline of milestones

| Year | Milestone | Why it mattered |
|---|---|---|
| 1950 | Alan Turing proposes the "Imitation Game" | Framed the question: can machines think and converse? |
| 1966 | ELIZA chatbot (MIT) | First chatbot; simple pattern matching fooled people |
| 1980s | Expert systems, early neural nets, backpropagation popularized (1986) | Showed networks could learn from data |
| 1997 | LSTM networks | Models could remember longer sequences |
| 2006-2012 | Deep learning revival; AlexNet wins ImageNet (2012) | GPUs + data + deep nets = huge leap |
| 2013 | Word2Vec | Words as vectors; meaning captured in numbers |
| 2014 | GANs (Ian Goodfellow), Seq2Seq models | First convincing generated images; machine translation |
| 2017 | "Attention Is All You Need" - the Transformer | The architecture behind every modern LLM |
| 2018 | BERT (Google), GPT-1 (OpenAI) | Pretraining + fine-tuning becomes the norm |
| 2019-2020 | GPT-2, GPT-3 (175B parameters) | Scale unlocks surprising abilities, few-shot learning |
| 2020-2022 | Diffusion models: DALL-E 2, Stable Diffusion, Midjourney | Photorealistic image generation for everyone |
| Nov 2022 | ChatGPT launches | 100M users in two months; GenAI goes mainstream |
| 2023 | GPT-4, Claude, Llama, Gemini; open-source boom | Multimodal models, open weights, competition |
| 2024-2025 | Reasoning models, agents, long context, video generation | Models that think step by step and use tools |
| 2026 | Agentic AI everywhere | Models that complete multi-hour tasks autonomously |

## Three forces behind the explosion

1. **Data:** The internet created trillions of words, billions of images and millions of hours of video to learn from.
2. **Compute:** GPUs (and later TPUs and custom AI chips) made training massive neural networks practical.
3. **Algorithms:** The Transformer architecture (2017) scaled far better than anything before it. Diffusion models solved image generation.

!! When explaining history on camera, show the timeline table as a slide and zoom into three moments: 2017 (Transformer), 2020 (GPT-3), and 2022 (ChatGPT). These are the "aha" points.

## The scaling insight

Around 2020, researchers noticed something remarkable: when you make a language model bigger, train it on more data, and use more compute, its performance improves **predictably**. These are called **scaling laws**. Even more surprising, larger models showed **emergent abilities**: skills like arithmetic, translation and coding that smaller models simply could not do. We'll cover this in depth in Session 7.

# Part 4 - The Generative AI Landscape (25:00 - 35:00)

## Modalities: what can be generated?

| Modality | What it creates | Example models / tools |
|---|---|---|
| Text | Answers, essays, summaries, chat | Claude, GPT, Gemini, Llama, Mistral |
| Code | Programs, tests, bug fixes | Claude Code, GitHub Copilot, Cursor |
| Images | Art, photos, designs | Midjourney, DALL-E, Stable Diffusion, Imagen |
| Audio & Music | Speech, voices, songs | ElevenLabs, Suno, Whisper (speech-to-text) |
| Video | Short clips, animation | Sora, Veo, Runway, Kling |
| 3D & Science | 3D assets, protein structures, molecules | AlphaFold, Point-E |

## Model families (we'll study each)

- **Transformers / LLMs** (Sessions 6-12): predict the next token. Dominant for text and code.
- **Diffusion models** (Session 24): start from noise and gradually "denoise" into an image.
- **GANs** (Session 24): a generator and a discriminator compete until the fakes look real.
- **VAEs** (Session 24): compress data into a latent space and decode new samples from it.
- **Multimodal models** (Session 25): combine encoders for images, audio and text into one model.

## Open vs closed models

| | Closed (proprietary) | Open-weight |
|---|---|---|
| Examples | Claude, GPT, Gemini | Llama, Mistral, Qwen, DeepSeek, Gemma |
| Access | Through an API or app | Download weights and run yourself |
| Pros | Usually most capable, no infrastructure to manage | Full control, privacy, can fine-tune, no per-call fee |
| Cons | Cost per token, data leaves your machine | Need GPUs, more engineering work |

## How a chatbot actually works (high level)

1. **Pretraining:** The model reads a huge amount of text and learns to predict the next token. This produces a "base model" that knows language and facts but isn't a helpful assistant yet.
2. **Fine-tuning:** It's trained on examples of good conversations (instruction tuning).
3. **Alignment:** Human and AI feedback (RLHF and related methods) teach it to be helpful, honest and harmless.
4. **Inference:** You send a prompt; the model generates a response one token at a time.

> Think of it like education. Pretraining is reading the entire library. Fine-tuning is learning how to be a good teaching assistant. Alignment is learning the manners and values of a good professional.

---

# Part 5 - Hands-on Demo: Your First LLM Call (35:00 - 50:00)

> Enough theory, let's build. In the next fifteen minutes we'll set up Python, call a large language model, and see how one setting, temperature, changes the creativity of the output.

## Step 1: Set up your environment

```
# Create a project folder and a virtual environment
mkdir genai-30-sessions
cd genai-30-sessions
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Install the OpenAI and Google Gemini SDKs
pip install openai google-genai python-dotenv
```

## Step 2: Get an API key

1. **OpenAI:** create an account at platform.openai.com and generate a key under *API keys* (pay as you go).
2. **Gemini:** sign in at aistudio.google.com and click *Get API key* (free tier, with a small daily limit).
3. Store it as an environment variable. Never paste it into code you share.

```
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
$env:GEMINI_API_KEY = "AIza..."
# macOS / Linux
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="AIza..."
# Or put both keys in 3_Python_Programs/.env (the course programs read it automatically)
```

!! Never commit API keys to GitHub. Bots scan public repositories within minutes. Use environment variables or a .env file that's listed in .gitignore.

## Step 3: Your first call

```
# 3_Python_Programs/session_01_what_is_genai/01_first_call_openai.py
from common.config import openai_client, OPENAI_MODEL

# STEP 1: create the client. It reads OPENAI_API_KEY from 3_Python_Programs/.env
client = openai_client()

# STEP 2: send a request. "input" is our prompt, "max_output_tokens" caps the reply length.
response = client.responses.create(
    model=OPENAI_MODEL,
    input="Explain Generative AI to a 10-year-old in 3 sentences.",
    max_output_tokens=300,
)

# STEP 3: print the generated text. output_text joins all text pieces of the reply.
print(response.output_text)

# STEP 4: tokens are how usage is measured and billed.
print("\nTokens used:", response.usage.input_tokens, "in /", response.usage.output_tokens, "out")

# 3_Python_Programs/session_01_what_is_genai/01_first_call_gemini.py
from common.config import gemini_client, gemini_config, GEMINI_MODEL

# STEP 1: create the client. It reads GEMINI_API_KEY from 3_Python_Programs/.env
client = gemini_client()

# STEP 2: send a request. Settings go in a config object.
# gemini_config() = types.GenerateContentConfig with Gemini 'thinking' switched off (see common/config.py).
response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents="Explain Generative AI to a 10-year-old in 3 sentences.",
    config=gemini_config(max_output_tokens=300),
)

# STEP 3: print the generated text.
print(response.text)

# STEP 4: token usage lives in usage_metadata.
u = response.usage_metadata
print("\nTokens used:", u.prompt_token_count, "in /", u.candidates_token_count, "out")
```

Run it with `python 01_first_call_openai.py` or `python 01_first_call_gemini.py`. You should see a short, kid-friendly explanation and the token count.

## Step 4: Explore temperature

**Temperature** controls randomness. Low temperature (close to 0) makes the model pick the most likely tokens, so the output is focused and repeatable. Higher temperature (close to 1) makes the output more varied and creative.

```
# 3_Python_Programs/session_01_what_is_genai/02_temperature_openai.py
# Gemini version: 02_temperature_gemini.py
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
prompt = "Give me a one-line slogan for a coffee shop run by robots."

for temp in [0.0, 0.5, 1.0]:                 # STEP 1: loop over temperatures
    print(f"\n--- temperature = {temp} ---")
    for run in range(3):                      # STEP 2: same prompt 3 times
        r = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=temp,                 # STEP 3: the setting we are studying
            max_output_tokens=60,
        )
        print(f"  run {run + 1}: {r.output_text.strip()}")
```

**What to point out on camera:** at temperature 0 the three runs are nearly identical; at 1.0 they differ a lot. Generation is sampling from a probability distribution, exactly what we discussed in Part 2.

## Step 5: A tiny chatbot loop

```
# 3_Python_Programs/session_01_what_is_genai/03_chatbot_openai.py
# Gemini version: 03_chatbot_gemini.py
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
history = []    # list of {"role": ..., "content": ...} messages = the conversation memory

print("MVC GenAI Chatbot (OpenAI) - type 'quit' to exit")
while True:
    user = input("\nYou: ").strip()
    if user.lower() in {"quit", "exit"}:
        break
    if not user:                                               # ignore an empty Enter
        continue
    history.append({"role": "user", "content": user})        # STEP 1: remember the user turn

    r = client.responses.create(
        model=OPENAI_MODEL,
        instructions="You are a friendly tutor for the MVC GenAI course. Keep answers short.",  # system prompt
        input=history,                                         # STEP 2: send the FULL history
        max_output_tokens=500,
    )
    reply = r.output_text
    history.append({"role": "assistant", "content": reply})  # STEP 3: remember the bot turn
    print("Bot:", reply, f"\n   [input tokens this turn: {r.usage.input_tokens}]")
```

Key insight: **the model has no memory of its own.** The "memory" is just us sending the whole conversation history every time. We'll explore this deeply in Session 12 (context windows).

!! No API key or budget? You can follow along with a free local model using Ollama (covered in Session 23). Install Ollama, run `ollama run llama3.2`, and chat in your terminal.

# Part 6 - Real-world Use Cases & Pitfalls (50:00 - 55:00)

## Where Generative AI shines

- **Content & communication:** drafting emails, blogs, marketing copy, translations
- **Software development:** writing code, explaining code, generating tests, debugging
- **Customer support:** chatbots that answer from company documents (RAG, Sessions 14-15)
- **Knowledge work:** summarizing reports, extracting data from documents, research assistance
- **Creative work:** concept art, music drafts, video storyboards
- **Science & healthcare:** protein structure prediction, drug discovery, medical note drafting

## Common pitfalls

| Pitfall | What happens | Mitigation |
|---|---|---|
| Hallucinations | Confident, wrong answers or fake citations | Ground answers in sources (RAG), verify facts |
| Knowledge cutoff | The model doesn't know recent events | Provide current info in the prompt, use search tools |
| Bias | Outputs reflect biases in training data | Test diverse inputs, add guidelines, human review |
| Privacy | Sensitive data sent to third-party APIs | Check data policies, redact data, use local models |
| Over-trust | Users accept outputs without checking | Keep a human in the loop for important decisions |
| Cost surprises | Token usage adds up at scale | Monitor usage, cache, choose right-sized models (Session 12) |

# Part 7 - Recap, Quiz & Roadmap (55:00 - 60:00)

## Key takeaways

- Generative AI **creates** new content by learning the probability distribution of training data.
- LLMs generate text **one token at a time** by predicting the most likely next token.
- The explosion came from **data + compute + the Transformer**.
- There are many modalities (text, code, image, audio, video) and model families (Transformers, diffusion, GANs, VAEs).
- Calling an LLM takes about 10 lines of Python. **Temperature** controls randomness.
- Models hallucinate, so always verify important outputs.

## Quiz

1. What is the main difference between discriminative and generative models?
2. What does "autoregressive generation" mean?
3. Which 2017 paper introduced the Transformer architecture?
4. What happens to the output when you raise the temperature?
5. Does an LLM remember previous messages by itself? How does a chatbot "remember"?

### Answers

1. Discriminative models predict a label for an input (classify); generative models learn the data distribution and create new samples.
2. Generating output one token at a time, each new token conditioned on all previous tokens.
3. "Attention Is All You Need" (Vaswani et al., Google, 2017).
4. The output becomes more random, varied and creative (and less predictable).
5. No. The application resends the whole conversation history with every request.

## Homework

1. Set up Python and the virtual environment, and run `01_first_call_openai.py` or `01_first_call_gemini.py`.
2. Run the temperature demo with your own prompt and write down what you observe.
3. Try one GenAI tool from each modality (text, image, audio) and note one strength and one weakness of each.
4. Comment on the video: what do you want to build by the end of the 30 sessions?

## The 30-Session Roadmap

| Module | Sessions | Theme |
|---|---|---|
| 1. Foundations | 1 - 6 | GenAI intro, ML basics, neural nets, NLP, sequence models, Transformers |
| 2. Large Language Models | 7 - 12 | Training LLMs, model landscape, prompting, APIs, tokens & cost |
| 3. Building Applications | 13 - 19 | Embeddings, vector DBs, RAG, frameworks, tool use, agents, MCP |
| 4. Customizing Models | 20 - 23 | Fine-tuning, LoRA/QLoRA, RLHF/DPO, local open models |
| 5. Beyond Text | 24 - 26 | Image generation, multimodal AI, code generation |
| 6. Production & Future | 27 - 30 | Evaluation, safety, deployment, capstone & careers |

## Next session

> In Session 2 we go one layer deeper: what's the difference between AI, Machine Learning, Deep Learning and Generative AI? And we'll build the math intuition you need (vectors, probability and gradient descent) without the scary formulas. See you there, and don't forget to subscribe to MVC!
