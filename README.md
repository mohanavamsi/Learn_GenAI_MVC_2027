# Learn GenAI with MVC: Learning Generative AI in 30 Sessions (2027)

A complete, free course that takes you from **"What is Generative AI?"** to **building, evaluating and deploying your own AI applications**. There are 30 sessions of about 1 hour each, created by **Mohana Vamsi Chidipilli** for the **MVC** YouTube channel.

📺 **Watch the videos:** [youtube.com/@mohanavamsichidipilli](https://www.youtube.com/@mohanavamsichidipilli)

Every session comes with:
- 📄 **a PDF handout**: the full lesson with explanations, diagrams, a quiz and homework
- 📊 **slides as a PDF**: open them on any phone or laptop, no PowerPoint needed
- 💻 **runnable Python programs**, with an **OpenAI** and a **Google Gemini** version of every AI program

Plus, for the whole course: two-page [cheat sheets](5_Cheat_Sheets/) for each module, a [glossary](GLOSSARY.md) of every term,
a [progress tracker](PROGRESS.md), an [FAQ](FAQ.md) and the [roadmap](ROADMAP.md).
**Up to date for 2027:** table-aware RAG (Session 15), LangGraph (16), A2A agents (19), GRPO training (22), the Gemini Live API (25)
and OpenTelemetry tracing of real apps (29).

## 🚀 Start here

**New to Python or programming?** Follow the beginner guide: **[3_Python_Programs/GETTING_STARTED.md](3_Python_Programs/GETTING_STARTED.md)**. It takes you from an empty computer to your first AI program in about 30 minutes.

Already comfortable with Python?
```bash
cd 3_Python_Programs
powershell -ExecutionPolicy Bypass -File setup.ps1     # Windows   (macOS/Linux: bash setup.sh)
python check_setup.py --online                         # checks Python, packages and API keys
cd session_01_what_is_genai
python 01_first_call_gemini.py
```

## 🧭 Choose your path

Everyone can take this course. Pick the row that sounds like you; every session README also shows its level,
whether it needs an API key or a GPU, and how many free Gemini requests it uses.

| You are... | Start with | How to study | Fine to skim at first |
|---|---|---|---|
| 🟢 **Beginner**: new to Python or to AI | [GETTING_STARTED.md](3_Python_Programs/GETTING_STARTED.md), then Sessions 1, 2, 8 and 9 | Run each program as it is. Read its top comment and the `STEP` comments, then try its "Try:" experiment. Use the free Gemini key. | The GPU sessions (20-22, 24): read the handout now, run them later on Google Colab |
| 🟡 **Intermediate**: you know Python and have used ChatGPT or an API | Session 1 (quickly), then Sessions 9-17 | Compare each `_gemini.py` with its `_openai.py` twin. Do the exercises before opening `solutions/`. Point the RAG app (14-15) at your own PDFs. | Sessions 2-3 if you already know ML basics |
| ⚡ **Builder fast track**: you want to build apps quickly | Sessions 1, 4, 6, then 8-19 | Skim the theory parts of 2-5 later; every hands-on part works on its own | Sessions 2, 3, 5 and 7 at first |
| 🔴 **Advanced**: you have built things with LLM APIs | Sessions 6, 10-12, then 15, 17-22 and 27-29 | Read `3_Python_Programs/common/config.py`, run the training sessions on Colab, add evals and CI to your own project (27, 29), extend StudyBuddy (30) | Sessions 1, 8 and 9 |

🟢 Beginner · 🟡 Intermediate · 🔴 Advanced · ⚡ Builder fast track · 🎓 Capstone (everyone finishes here)

**The whole course can be done for free:** the Gemini free tier for the API programs, local programs that need
no key at all (most of Sessions 2-7, 13, 21 and 23), Ollama for local models (Session 23) and Google Colab's free GPU
for training (Sessions 20-24). The free Gemini tier allows about 20 requests per day **per model**; see
[3_Python_Programs/README.md](3_Python_Programs/README.md#5-working-on-the-gemini-free-tier) for how to keep going when you hit it.

## 📁 What's in this repository

| Folder | Contents |
|---|---|
| [`1_Handouts_PDF/`](1_Handouts_PDF/) | 30 PDF handouts, ready to read or print |
| [`2_Slides_PDF/`](2_Slides_PDF/) | 30 slide decks as PDF (16:9), the same slides used in the videos |
| [`3_Python_Programs/`](3_Python_Programs/) | Runnable code: one folder per session, plus setup scripts and the beginner guide |
| [`3_Python_Programs/mini_projects/`](3_Python_Programs/mini_projects/) | 🛠️ 7 small, complete apps (chatbot, RAG, agent, text-to-SQL...) with Gemini or OpenAI |
| [`4_Course_Notes_Markdown/`](4_Course_Notes_Markdown/) | The source text of all 30 sessions (Markdown), easy to read right here on GitHub |
| [`5_Cheat_Sheets/`](5_Cheat_Sheets/) | A two-page summary of each of the 6 modules (Markdown and PDF), great for revision |
| [`GLOSSARY.md`](GLOSSARY.md) · [`PROGRESS.md`](PROGRESS.md) · [`FAQ.md`](FAQ.md) | Every term in one sentence · your checklist for 30 sessions · answers to common questions |

## 🛠️ Mini projects: 7 small apps you can show off

After learning each technique, see it inside a complete app. Each is one Streamlit web app with sample data and a
Gemini/OpenAI switch. Details: [3_Python_Programs/mini_projects/](3_Python_Programs/mini_projects/).

| App | After session | Level |
|---|---|---|
| 🎓 [Study Buddy Chatbot](3_Python_Programs/mini_projects/01_study_buddy_chatbot/): personas, memory, streaming | 12 | 🟢 |
| 🧾 [Resume ↔ Job Matcher](3_Python_Programs/mini_projects/03_resume_job_matcher/): structured output, rubrics | 10 | 🟢 |
| 📚 [Company Policy Q&A](3_Python_Programs/mini_projects/02_policy_qa_rag/): RAG with citations | 15 | 🟡 |
| 📝 [Transcript Summarizer](3_Python_Programs/mini_projects/06_transcript_summarizer/): meetings and YouTube videos | 15 | 🟡 |
| 🧾 [Expense Assistant](3_Python_Programs/mini_projects/04_expense_assistant/): read receipts with vision | 25 | 🟡 |
| 🧳 [Travel Planner Agent](3_Python_Programs/mini_projects/05_travel_planner_agent/): tools and the agent loop | 18 | 🔴 |
| 🗄️ [Chat with Your Data](3_Python_Programs/mini_projects/07_chat_with_data_sql/): text-to-SQL with guardrails | 18 | 🔴 |

## 📚 All 30 sessions

| # | Session | Level | Handout | Slides | Programs |
|---|---|---|---|---|---|
| | **Module 1 - Foundations** | | | | |
| 1 | What is Generative AI? History, Landscape & Course Roadmap | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_01_What_is_Generative_AI_History_Landscape_Course_Roa.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_01_What_is_Generative_AI_History_Landscape_Course_Roa.pdf) | [Code](3_Python_Programs/session_01_what_is_genai/) |
| 2 | AI vs ML vs Deep Learning vs GenAI & the Core Math Intuition | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_02_AI_vs_ML_vs_Deep_Learning_vs_GenAI_the_Core_Math_I.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_02_AI_vs_ML_vs_Deep_Learning_vs_GenAI_the_Core_Math_I.pdf) | [Code](3_Python_Programs/session_02_ai_ml_dl_math/) |
| 3 | Neural Networks from Scratch | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_03_Neural_Networks_from_Scratch.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_03_Neural_Networks_from_Scratch.pdf) | [Code](3_Python_Programs/session_03_neural_networks/) |
| 4 | NLP Basics - Tokens, Tokenization & Embeddings | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_04_NLP_Basics_Tokens_Tokenization_Embeddings.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_04_NLP_Basics_Tokens_Tokenization_Embeddings.pdf) | [Code](3_Python_Programs/session_04_nlp_tokens_embeddings/) |
| 5 | Sequence Models - RNNs, LSTMs & Why Attention Was Needed | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_05_Sequence_Models_RNNs_LSTMs_Why_Attention_Was_Neede.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_05_Sequence_Models_RNNs_LSTMs_Why_Attention_Was_Neede.pdf) | [Code](3_Python_Programs/session_05_sequence_models/) |
| 6 | Attention & the Transformer Architecture | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_06_Attention_the_Transformer_Architecture.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_06_Attention_the_Transformer_Architecture.pdf) | [Code](3_Python_Programs/session_06_transformers/) |
| | **Module 2 - Large Language Models** | | | | |
| 7 | How LLMs Are Trained - Pretraining, Scaling Laws & Data | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_07_How_LLMs_Are_Trained_Pretraining_Scaling_Laws_Data.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_07_How_LLMs_Are_Trained_Pretraining_Scaling_Laws_Data.pdf) | [Code](3_Python_Programs/session_07_how_llms_are_trained/) |
| 8 | The LLM Landscape - Claude, GPT, Gemini, Llama & Choosing a Model | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_08_The_LLM_Landscape_Claude_GPT_Gemini_Llama_Choosing.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_08_The_LLM_Landscape_Claude_GPT_Gemini_Llama_Choosing.pdf) | [Code](3_Python_Programs/session_08_llm_landscape/) |
| 9 | Prompt Engineering Fundamentals | 🟢 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_09_Prompt_Engineering_Fundamentals.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_09_Prompt_Engineering_Fundamentals.pdf) | [Code](3_Python_Programs/session_09_prompt_engineering/) |
| 10 | Advanced Prompting - Few-shot, Chain-of-Thought & Structured Output | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_10_Advanced_Prompting_Few_shot_Chain_of_Thought_Struc.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_10_Advanced_Prompting_Few_shot_Chain_of_Thought_Struc.pdf) | [Code](3_Python_Programs/session_10_advanced_prompting/) |
| 11 | Working with LLM APIs in Python - Parameters, Streaming & Errors | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_11_Working_with_LLM_APIs_in_Python_Parameters_Streami.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_11_Working_with_LLM_APIs_in_Python_Parameters_Streami.pdf) | [Code](3_Python_Programs/session_11_llm_apis/) |
| 12 | Tokens, Context Windows, Caching & Cost Optimization | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_12_Tokens_Context_Windows_Caching_Cost_Optimization.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_12_Tokens_Context_Windows_Caching_Cost_Optimization.pdf) | [Code](3_Python_Programs/session_12_tokens_context_cost/) |
| | **Module 3 - Building Applications** | | | | |
| 13 | Embeddings & Vector Databases | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_13_Embeddings_Vector_Databases.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_13_Embeddings_Vector_Databases.pdf) | [Code](3_Python_Programs/session_13_embeddings_vector_db/) |
| 14 | RAG Part 1 - Retrieval-Augmented Generation Architecture & Basic Pipeline | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_14_RAG_Part_1_Retrieval_Augmented_Generation_Architec.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_14_RAG_Part_1_Retrieval_Augmented_Generation_Architec.pdf) | [Code](3_Python_Programs/session_14_rag_basics/) |
| 15 | RAG Part 2 - Chunking, Retrieval Quality, Reranking & Evaluation | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_15_RAG_Part_2_Chunking_Retrieval_Quality_Reranking_Ev.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_15_RAG_Part_2_Chunking_Retrieval_Quality_Reranking_Ev.pdf) | [Code](3_Python_Programs/session_15_rag_advanced/) |
| 16 | Frameworks - LangChain, LlamaIndex & When You Don't Need Them | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_16_Frameworks_LangChain_LlamaIndex_When_You_Don_t_Nee.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_16_Frameworks_LangChain_LlamaIndex_When_You_Don_t_Nee.pdf) | [Code](3_Python_Programs/session_16_frameworks/) |
| 17 | Tool Use & Function Calling | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_17_Tool_Use_Function_Calling.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_17_Tool_Use_Function_Calling.pdf) | [Code](3_Python_Programs/session_17_tool_use/) |
| 18 | AI Agents - The Agent Loop, Planning & Memory | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_18_AI_Agents_The_Agent_Loop_Planning_Memory.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_18_AI_Agents_The_Agent_Loop_Planning_Memory.pdf) | [Code](3_Python_Programs/session_18_ai_agents/) |
| 19 | Multi-Agent Systems & MCP (Model Context Protocol) | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_19_Multi_Agent_Systems_MCP_Model_Context_Protocol.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_19_Multi_Agent_Systems_MCP_Model_Context_Protocol.pdf) | [Code](3_Python_Programs/session_19_multi_agent_mcp/) |
| | **Module 4 - Customizing Models** | | | | |
| 20 | Fine-tuning Fundamentals - SFT and When to Fine-tune vs RAG | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_20_Fine_tuning_Fundamentals_SFT_and_When_to_Fine_tune.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_20_Fine_tuning_Fundamentals_SFT_and_When_to_Fine_tune.pdf) | [Code](3_Python_Programs/session_20_fine_tuning_basics/) |
| 21 | Parameter-Efficient Fine-tuning - LoRA & QLoRA Hands-on | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_21_Parameter_Efficient_Fine_tuning_LoRA_QLoRA_Hands_o.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_21_Parameter_Efficient_Fine_tuning_LoRA_QLoRA_Hands_o.pdf) | [Code](3_Python_Programs/session_21_lora_qlora/) |
| 22 | RLHF, DPO & Alignment | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_22_RLHF_DPO_Alignment.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_22_RLHF_DPO_Alignment.pdf) | [Code](3_Python_Programs/session_22_rlhf_dpo/) |
| 23 | Running Open Models Locally - Ollama, Quantization & Hugging Face | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_23_Running_Open_Models_Locally_Ollama_Quantization_Hu.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_23_Running_Open_Models_Locally_Ollama_Quantization_Hu.pdf) | [Code](3_Python_Programs/session_23_local_models/) |
| | **Module 5 - Beyond Text** | | | | |
| 24 | Image Generation - GANs, VAEs & Diffusion Models | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_24_Image_Generation_GANs_VAEs_Diffusion_Models.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_24_Image_Generation_GANs_VAEs_Diffusion_Models.pdf) | [Code](3_Python_Programs/session_24_image_generation/) |
| 25 | Multimodal AI - Vision, Audio & Video | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_25_Multimodal_AI_Vision_Audio_Video.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_25_Multimodal_AI_Vision_Audio_Video.pdf) | [Code](3_Python_Programs/session_25_multimodal/) |
| 26 | Code Generation & AI Coding Assistants | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_26_Code_Generation_AI_Coding_Assistants.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_26_Code_Generation_AI_Coding_Assistants.pdf) | [Code](3_Python_Programs/session_26_code_generation/) |
| | **Module 6 - Production & the Future** | | | | |
| 27 | Evaluating LLM Apps - Metrics, LLM-as-Judge & Test Suites | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_27_Evaluating_LLM_Apps_Metrics_LLM_as_Judge_Test_Suit.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_27_Evaluating_LLM_Apps_Metrics_LLM_as_Judge_Test_Suit.pdf) | [Code](3_Python_Programs/session_27_evaluation/) |
| 28 | Safety, Ethics, Hallucinations & Security (Prompt Injection) | 🟡 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_28_Safety_Ethics_Hallucinations_Security_Prompt_Injec.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_28_Safety_Ethics_Hallucinations_Security_Prompt_Injec.pdf) | [Code](3_Python_Programs/session_28_safety_security/) |
| 29 | Deploying GenAI Apps - Streamlit, FastAPI, Docker & LLMOps | 🔴 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_29_Deploying_GenAI_Apps_Streamlit_FastAPI_Docker_LLMO.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_29_Deploying_GenAI_Apps_Streamlit_FastAPI_Docker_LLMO.pdf) | [Code](3_Python_Programs/session_29_deployment/) |
| 30 | Capstone Project, Career Roadmap & the Future of GenAI | 🎓 | [PDF](1_Handouts_PDF/MVC_GenAI_Session_30_Capstone_Project_Career_Roadmap_the_Future_of_GenA.pdf) | [Slides](2_Slides_PDF/MVC_GenAI_Session_30_Capstone_Project_Career_Roadmap_the_Future_of_GenA.pdf) | [Code](3_Python_Programs/session_30_capstone/) |

## 🔑 What you need
- A computer with **Python 3.10+** (Windows, macOS or Linux)
- At least one API key:
  - **Google Gemini:** free tier, about 20 requests per day per model. Get it at https://aistudio.google.com/apikey
  - **OpenAI:** paid, pay as you go. Get it at https://platform.openai.com/api-keys
- Optional: a GPU, or free **Google Colab**, for the training and image sessions (20–24)

## 📜 License

- **Code** (`3_Python_Programs/`): [MIT License](LICENSE). Use it freely in your own projects, including commercial ones.
- **Course content** (`1_Handouts_PDF/`, `2_Slides_PDF/`, `4_Course_Notes_Markdown/`, `5_Cheat_Sheets/`, glossary and FAQ): [CC BY-NC 4.0](LICENSE-CONTENT.md). Share and adapt it with credit to Mohana Vamsi Chidipilli (MVC), but not for commercial use.

## 📺 About
Created by **Mohana Vamsi Chidipilli** for the **[MVC YouTube channel](https://www.youtube.com/@mohanavamsichidipilli)**. If this course helps you, [subscribe to the channel](https://www.youtube.com/@mohanavamsichidipilli), star ⭐ this repository, and share your capstone project in the comments!
