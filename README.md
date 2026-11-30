# Learn GenAI with MVC: Learning Generative AI in 30 Sessions (2027)

A complete, free course that takes you from **"What is Generative AI?"** to **building, evaluating and deploying your own AI applications**. There are 30 sessions of about 1 hour each, created by **Mohana Vamsi Chidipilli** for the **MVC** YouTube channel.

📺 **Watch the videos:** [youtube.com/@mohanavamsichidipilli](https://www.youtube.com/@mohanavamsichidipilli)

Every session comes with:
- 📄 **a PDF handout**: the full lesson with explanations, diagrams, a quiz and homework
- 📊 **a slide deck** (PowerPoint), with speaker notes
- 💻 **runnable Python programs**, with an **OpenAI** and a **Google Gemini** version of every AI program

## 🚀 Start here

**New to Python or programming?** Follow the beginner guide: **[programs/GETTING_STARTED.md](programs/GETTING_STARTED.md)**. It takes you from an empty computer to your first AI program in about 30 minutes.

Already comfortable with Python?
```bash
cd programs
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
| 🟢 **Beginner**: new to Python or to AI | [GETTING_STARTED.md](programs/GETTING_STARTED.md), then Sessions 1, 2, 8 and 9 | Run each program as it is. Read its top comment and the `STEP` comments, then try its "Try:" experiment. Use the free Gemini key. | The GPU sessions (20-22, 24): read the handout now, run them later on Google Colab |
| 🟡 **Intermediate**: you know Python and have used ChatGPT or an API | Session 1 (quickly), then Sessions 9-17 | Compare each `_gemini.py` with its `_openai.py` twin. Do the exercises before opening `solutions/`. Point the RAG app (14-15) at your own PDFs. | Sessions 2-3 if you already know ML basics |
| 🔴 **Advanced**: you have built things with LLM APIs | Sessions 6, 10-12, then 15, 17-22 and 27-29 | Read `programs/common/config.py`, run the training sessions on Colab, add evals and CI to your own project (27, 29), extend StudyBuddy (30) | Sessions 1, 8 and 9 |

🟢 Beginner · 🟡 Intermediate · 🔴 Advanced · 🎓 Capstone (everyone finishes here)

**The whole course can be done for free:** the Gemini free tier for the API programs, local programs that need
no key at all (most of Sessions 2-7, 13, 21 and 23), Ollama for local models (Session 23) and Google Colab's free GPU
for training (Sessions 20-24). The free Gemini tier allows about 20 requests per day **per model**; see
[programs/README.md](programs/README.md#5-working-on-the-gemini-free-tier) for how to keep going when you hit it.

## 📁 What's in this repository

| Folder | Contents |
|---|---|
| [`course_notes/`](course_notes/) | The source text of all 30 sessions (Markdown), easy to read right here on GitHub |
| [`pdfs/`](pdfs/) | 30 PDF handouts, ready to read or print |
| [`slides/`](slides/) | 30 PowerPoint decks with speaker notes (they also open in Google Slides) |
| [`programs/`](programs/) | Runnable code: one folder per session, plus setup scripts and the beginner guide |

## 📚 All 30 sessions

| # | Session | Level | Handout | Slides | Programs |
|---|---|---|---|---|---|
| | **Module 1 - Foundations** | | | | |
| 1 | What is Generative AI? History, Landscape & Course Roadmap | 🟢 | [PDF](pdfs/MVC_GenAI_Session_01_What_is_Generative_AI_History_Landscape_Course_Roa.pdf) | [Slides](slides/MVC_GenAI_Session_01_What_is_Generative_AI_History_Landscape_Course_Roa.pptx) | [Code](programs/session_01_what_is_genai/) |
| 2 | AI vs ML vs Deep Learning vs GenAI & the Core Math Intuition | 🟢 | [PDF](pdfs/MVC_GenAI_Session_02_AI_vs_ML_vs_Deep_Learning_vs_GenAI_the_Core_Math_I.pdf) | [Slides](slides/MVC_GenAI_Session_02_AI_vs_ML_vs_Deep_Learning_vs_GenAI_the_Core_Math_I.pptx) | [Code](programs/session_02_ai_ml_dl_math/) |
| 3 | Neural Networks from Scratch | 🟢 | [PDF](pdfs/MVC_GenAI_Session_03_Neural_Networks_from_Scratch.pdf) | [Slides](slides/MVC_GenAI_Session_03_Neural_Networks_from_Scratch.pptx) | [Code](programs/session_03_neural_networks/) |
| 4 | NLP Basics - Tokens, Tokenization & Embeddings | 🟢 | [PDF](pdfs/MVC_GenAI_Session_04_NLP_Basics_Tokens_Tokenization_Embeddings.pdf) | [Slides](slides/MVC_GenAI_Session_04_NLP_Basics_Tokens_Tokenization_Embeddings.pptx) | [Code](programs/session_04_nlp_tokens_embeddings/) |
| 5 | Sequence Models - RNNs, LSTMs & Why Attention Was Needed | 🟡 | [PDF](pdfs/MVC_GenAI_Session_05_Sequence_Models_RNNs_LSTMs_Why_Attention_Was_Neede.pdf) | [Slides](slides/MVC_GenAI_Session_05_Sequence_Models_RNNs_LSTMs_Why_Attention_Was_Neede.pptx) | [Code](programs/session_05_sequence_models/) |
| 6 | Attention & the Transformer Architecture | 🟡 | [PDF](pdfs/MVC_GenAI_Session_06_Attention_the_Transformer_Architecture.pdf) | [Slides](slides/MVC_GenAI_Session_06_Attention_the_Transformer_Architecture.pptx) | [Code](programs/session_06_transformers/) |
| | **Module 2 - Large Language Models** | | | | |
| 7 | How LLMs Are Trained - Pretraining, Scaling Laws & Data | 🟡 | [PDF](pdfs/MVC_GenAI_Session_07_How_LLMs_Are_Trained_Pretraining_Scaling_Laws_Data.pdf) | [Slides](slides/MVC_GenAI_Session_07_How_LLMs_Are_Trained_Pretraining_Scaling_Laws_Data.pptx) | [Code](programs/session_07_how_llms_are_trained/) |
| 8 | The LLM Landscape - Claude, GPT, Gemini, Llama & Choosing a Model | 🟢 | [PDF](pdfs/MVC_GenAI_Session_08_The_LLM_Landscape_Claude_GPT_Gemini_Llama_Choosing.pdf) | [Slides](slides/MVC_GenAI_Session_08_The_LLM_Landscape_Claude_GPT_Gemini_Llama_Choosing.pptx) | [Code](programs/session_08_llm_landscape/) |
| 9 | Prompt Engineering Fundamentals | 🟢 | [PDF](pdfs/MVC_GenAI_Session_09_Prompt_Engineering_Fundamentals.pdf) | [Slides](slides/MVC_GenAI_Session_09_Prompt_Engineering_Fundamentals.pptx) | [Code](programs/session_09_prompt_engineering/) |
| 10 | Advanced Prompting - Few-shot, Chain-of-Thought & Structured Output | 🟡 | [PDF](pdfs/MVC_GenAI_Session_10_Advanced_Prompting_Few_shot_Chain_of_Thought_Struc.pdf) | [Slides](slides/MVC_GenAI_Session_10_Advanced_Prompting_Few_shot_Chain_of_Thought_Struc.pptx) | [Code](programs/session_10_advanced_prompting/) |
| 11 | Working with LLM APIs in Python - Parameters, Streaming & Errors | 🟡 | [PDF](pdfs/MVC_GenAI_Session_11_Working_with_LLM_APIs_in_Python_Parameters_Streami.pdf) | [Slides](slides/MVC_GenAI_Session_11_Working_with_LLM_APIs_in_Python_Parameters_Streami.pptx) | [Code](programs/session_11_llm_apis/) |
| 12 | Tokens, Context Windows, Caching & Cost Optimization | 🟡 | [PDF](pdfs/MVC_GenAI_Session_12_Tokens_Context_Windows_Caching_Cost_Optimization.pdf) | [Slides](slides/MVC_GenAI_Session_12_Tokens_Context_Windows_Caching_Cost_Optimization.pptx) | [Code](programs/session_12_tokens_context_cost/) |
| | **Module 3 - Building Applications** | | | | |
| 13 | Embeddings & Vector Databases | 🟡 | [PDF](pdfs/MVC_GenAI_Session_13_Embeddings_Vector_Databases.pdf) | [Slides](slides/MVC_GenAI_Session_13_Embeddings_Vector_Databases.pptx) | [Code](programs/session_13_embeddings_vector_db/) |
| 14 | RAG Part 1 - Retrieval-Augmented Generation Architecture & Basic Pipeline | 🟡 | [PDF](pdfs/MVC_GenAI_Session_14_RAG_Part_1_Retrieval_Augmented_Generation_Architec.pdf) | [Slides](slides/MVC_GenAI_Session_14_RAG_Part_1_Retrieval_Augmented_Generation_Architec.pptx) | [Code](programs/session_14_rag_basics/) |
| 15 | RAG Part 2 - Chunking, Retrieval Quality, Reranking & Evaluation | 🟡 | [PDF](pdfs/MVC_GenAI_Session_15_RAG_Part_2_Chunking_Retrieval_Quality_Reranking_Ev.pdf) | [Slides](slides/MVC_GenAI_Session_15_RAG_Part_2_Chunking_Retrieval_Quality_Reranking_Ev.pptx) | [Code](programs/session_15_rag_advanced/) |
| 16 | Frameworks - LangChain, LlamaIndex & When You Don't Need Them | 🟡 | [PDF](pdfs/MVC_GenAI_Session_16_Frameworks_LangChain_LlamaIndex_When_You_Don_t_Nee.pdf) | [Slides](slides/MVC_GenAI_Session_16_Frameworks_LangChain_LlamaIndex_When_You_Don_t_Nee.pptx) | [Code](programs/session_16_frameworks/) |
| 17 | Tool Use & Function Calling | 🟡 | [PDF](pdfs/MVC_GenAI_Session_17_Tool_Use_Function_Calling.pdf) | [Slides](slides/MVC_GenAI_Session_17_Tool_Use_Function_Calling.pptx) | [Code](programs/session_17_tool_use/) |
| 18 | AI Agents - The Agent Loop, Planning & Memory | 🔴 | [PDF](pdfs/MVC_GenAI_Session_18_AI_Agents_The_Agent_Loop_Planning_Memory.pdf) | [Slides](slides/MVC_GenAI_Session_18_AI_Agents_The_Agent_Loop_Planning_Memory.pptx) | [Code](programs/session_18_ai_agents/) |
| 19 | Multi-Agent Systems & MCP (Model Context Protocol) | 🔴 | [PDF](pdfs/MVC_GenAI_Session_19_Multi_Agent_Systems_MCP_Model_Context_Protocol.pdf) | [Slides](slides/MVC_GenAI_Session_19_Multi_Agent_Systems_MCP_Model_Context_Protocol.pptx) | [Code](programs/session_19_multi_agent_mcp/) |
| | **Module 4 - Customizing Models** | | | | |
| 20 | Fine-tuning Fundamentals - SFT and When to Fine-tune vs RAG | 🔴 | [PDF](pdfs/MVC_GenAI_Session_20_Fine_tuning_Fundamentals_SFT_and_When_to_Fine_tune.pdf) | [Slides](slides/MVC_GenAI_Session_20_Fine_tuning_Fundamentals_SFT_and_When_to_Fine_tune.pptx) | [Code](programs/session_20_fine_tuning_basics/) |
| 21 | Parameter-Efficient Fine-tuning - LoRA & QLoRA Hands-on | 🔴 | [PDF](pdfs/MVC_GenAI_Session_21_Parameter_Efficient_Fine_tuning_LoRA_QLoRA_Hands_o.pdf) | [Slides](slides/MVC_GenAI_Session_21_Parameter_Efficient_Fine_tuning_LoRA_QLoRA_Hands_o.pptx) | [Code](programs/session_21_lora_qlora/) |
| 22 | RLHF, DPO & Alignment | 🔴 | [PDF](pdfs/MVC_GenAI_Session_22_RLHF_DPO_Alignment.pdf) | [Slides](slides/MVC_GenAI_Session_22_RLHF_DPO_Alignment.pptx) | [Code](programs/session_22_rlhf_dpo/) |
| 23 | Running Open Models Locally - Ollama, Quantization & Hugging Face | 🟡 | [PDF](pdfs/MVC_GenAI_Session_23_Running_Open_Models_Locally_Ollama_Quantization_Hu.pdf) | [Slides](slides/MVC_GenAI_Session_23_Running_Open_Models_Locally_Ollama_Quantization_Hu.pptx) | [Code](programs/session_23_local_models/) |
| | **Module 5 - Beyond Text** | | | | |
| 24 | Image Generation - GANs, VAEs & Diffusion Models | 🟡 | [PDF](pdfs/MVC_GenAI_Session_24_Image_Generation_GANs_VAEs_Diffusion_Models.pdf) | [Slides](slides/MVC_GenAI_Session_24_Image_Generation_GANs_VAEs_Diffusion_Models.pptx) | [Code](programs/session_24_image_generation/) |
| 25 | Multimodal AI - Vision, Audio & Video | 🟡 | [PDF](pdfs/MVC_GenAI_Session_25_Multimodal_AI_Vision_Audio_Video.pdf) | [Slides](slides/MVC_GenAI_Session_25_Multimodal_AI_Vision_Audio_Video.pptx) | [Code](programs/session_25_multimodal/) |
| 26 | Code Generation & AI Coding Assistants | 🟡 | [PDF](pdfs/MVC_GenAI_Session_26_Code_Generation_AI_Coding_Assistants.pdf) | [Slides](slides/MVC_GenAI_Session_26_Code_Generation_AI_Coding_Assistants.pptx) | [Code](programs/session_26_code_generation/) |
| | **Module 6 - Production & the Future** | | | | |
| 27 | Evaluating LLM Apps - Metrics, LLM-as-Judge & Test Suites | 🟡 | [PDF](pdfs/MVC_GenAI_Session_27_Evaluating_LLM_Apps_Metrics_LLM_as_Judge_Test_Suit.pdf) | [Slides](slides/MVC_GenAI_Session_27_Evaluating_LLM_Apps_Metrics_LLM_as_Judge_Test_Suit.pptx) | [Code](programs/session_27_evaluation/) |
| 28 | Safety, Ethics, Hallucinations & Security (Prompt Injection) | 🟡 | [PDF](pdfs/MVC_GenAI_Session_28_Safety_Ethics_Hallucinations_Security_Prompt_Injec.pdf) | [Slides](slides/MVC_GenAI_Session_28_Safety_Ethics_Hallucinations_Security_Prompt_Injec.pptx) | [Code](programs/session_28_safety_security/) |
| 29 | Deploying GenAI Apps - Streamlit, FastAPI, Docker & LLMOps | 🔴 | [PDF](pdfs/MVC_GenAI_Session_29_Deploying_GenAI_Apps_Streamlit_FastAPI_Docker_LLMO.pdf) | [Slides](slides/MVC_GenAI_Session_29_Deploying_GenAI_Apps_Streamlit_FastAPI_Docker_LLMO.pptx) | [Code](programs/session_29_deployment/) |
| 30 | Capstone Project, Career Roadmap & the Future of GenAI | 🎓 | [PDF](pdfs/MVC_GenAI_Session_30_Capstone_Project_Career_Roadmap_the_Future_of_GenA.pdf) | [Slides](slides/MVC_GenAI_Session_30_Capstone_Project_Career_Roadmap_the_Future_of_GenA.pptx) | [Code](programs/session_30_capstone/) |

## 🔑 What you need
- A computer with **Python 3.10+** (Windows, macOS or Linux)
- At least one API key:
  - **Google Gemini:** free tier, about 20 requests per day per model. Get it at https://aistudio.google.com/apikey
  - **OpenAI:** paid, pay as you go. Get it at https://platform.openai.com/api-keys
- Optional: a GPU, or free **Google Colab**, for the training and image sessions (20–24)

## 📜 License

- **Code** (`programs/`): [MIT License](LICENSE). Use it freely in your own projects, including commercial ones.
- **Course content** (`course_notes/`, `pdfs/`, `slides/`): [CC BY-NC 4.0](LICENSE-CONTENT.md). Share and adapt it with credit to Mohana Vamsi Chidipilli (MVC), but not for commercial use.

## 📺 About
Created by **Mohana Vamsi Chidipilli** for the **[MVC YouTube channel](https://www.youtube.com/@mohanavamsichidipilli)**. If this course helps you, [subscribe to the channel](https://www.youtube.com/@mohanavamsichidipilli), star ⭐ this repository, and share your capstone project in the comments!
