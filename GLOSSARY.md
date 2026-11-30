# 📖 Glossary: Generative AI from A to Z

Every important term in the course, in one plain sentence, with the session that teaches it.
Tip: press **Ctrl+F** (Cmd+F on a Mac) to find a word.

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [Z](#z)

## A
- **A2A (Agent-to-Agent protocol)**: an open standard that lets AI agents discover each other (through an Agent Card) and hand each other tasks. *Session 19*
- **Activation function**: the small function (ReLU, sigmoid, GELU...) applied after a neuron's weighted sum; it lets networks learn curves, not just straight lines. *Session 3*
- **Adapter**: a small set of extra trainable weights added to a frozen model, as in LoRA. *Session 21*
- **Agent**: an LLM that works in a loop: it decides which tool to use, looks at the result, and repeats until the goal is done. *Session 18*
- **Agent Card**: the public "business card" of an A2A agent: its name, skills and address. *Session 19*
- **Alignment**: training a model to be helpful, honest and harmless, i.e. to behave the way people intend. *Session 22*
- **API (Application Programming Interface)**: a way for one program to ask another for something; here, how your code talks to an AI model. *Sessions 1, 11*
- **API key**: a secret password that lets your program use a provider's API and bills your account. *Session 1*
- **Attention**: the mechanism that lets each token look at every other token and decide which ones matter for it. *Sessions 5, 6*
- **Autoregressive**: generating text one token at a time, each new token based on all the previous ones. *Sessions 1, 5*

## B
- **Backpropagation**: the method that works out how much each weight contributed to the error, so gradient descent knows how to change it. *Session 3*
- **Base model**: a model after pretraining only; it continues text but doesn't follow instructions well. *Session 7*
- **Benchmark**: a standard test set used to compare models; your own test set matters more. *Sessions 8, 27*
- **BM25**: a classic keyword-search ranking method; good at exact terms like product codes. *Session 13*
- **BPE (Byte Pair Encoding)**: a tokenizer that repeatedly merges the most frequent pair of symbols, building a vocabulary of word pieces. *Session 4*

## C
- **Caching (prompt caching)**: re-using the processed start of a prompt that repeats, making later calls cheaper and faster. *Session 12*
- **Chain-of-thought**: asking (or training) a model to reason step by step before answering. *Session 10*
- **Chunking**: splitting documents into smaller pieces before embedding them for RAG. *Sessions 14, 15*
- **CFG (Classifier-free guidance)**: in image diffusion, how strongly the image follows the prompt. *Session 24*
- **Context window**: the maximum number of tokens a model can read and write in one request. *Session 12*
- **Cosine similarity**: a score from -1 to 1 for how similar the direction of two vectors is; used to compare embeddings. *Sessions 2, 4*
- **Cross-encoder**: a model that reads a question and a passage together to score relevance; used for reranking. *Session 15*

## D
- **Data minimisation**: sending only the personal data you really need (or none) to an AI service. *Session 28*
- **Diffusion model**: an image model that learns to remove noise step by step, turning random noise into a picture. *Session 24*
- **DiT (Diffusion Transformer)**: an image generator that uses a Transformer instead of a U-Net to remove noise; behind Stable Diffusion 3 and FLUX. *Session 24*
- **Docker**: packages an app and everything it needs into a container that runs the same everywhere. *Session 29*
- **DPO (Direct Preference Optimization)**: aligns a model directly from pairs of "chosen vs rejected" answers, without a separate reward model. *Session 22*

## E
- **Embedding**: a list of numbers (a vector) that represents the meaning of a text; similar meanings give nearby vectors. *Sessions 4, 13*
- **Epoch**: one full pass of training over the whole dataset. *Sessions 3, 20*
- **Evaluation (evals)**: testing an AI app on a fixed set of cases to measure quality before and after changes. *Session 27*
- **Exponential backoff**: waiting longer after each failed retry (1 s, 2 s, 4 s...) so you don't overload a busy service. *Session 11*

## F
- **FastAPI**: a Python framework for building web APIs; used to serve the course's AI backend. *Session 29*
- **Few-shot prompting**: showing the model a few examples of the task inside the prompt. *Session 10*
- **Fine-tuning**: further training a pretrained model on your own examples to change its behaviour or style. *Session 20*
- **Flow matching**: training an image model to follow a straight path from noise to image, so fewer steps are needed. *Session 24*
- **Function calling**: see *Tool use*. *Session 17*

## G
- **GAN (Generative Adversarial Network)**: two networks, a generator and a critic, trained against each other to create realistic images. *Session 24*
- **Generative AI**: AI that creates new content (text, images, audio, code) instead of only classifying or predicting. *Session 1*
- **GGUF**: a file format for quantized models that run on ordinary computers (used by llama.cpp and Ollama). *Session 23*
- **GPU**: a chip with thousands of small cores that do many calculations in parallel; the workhorse of AI training. *Sessions 7, 20*
- **Gradient descent**: the training method: change each weight a little in the direction that reduces the error, and repeat. *Session 2*
- **Grounding**: making answers rely on provided sources (documents, web search) instead of the model's memory. *Sessions 14, 18*
- **GRPO (Group Relative Policy Optimization)**: a reinforcement-learning method that scores a group of answers and favours the ones better than the group average. *Session 22*
- **Guardrails**: checks around an AI app (input screening, output filters, step limits) that keep it safe and on task. *Sessions 18, 26, 30*

## H
- **Hallucination**: a fluent, confident answer that is false or made up. *Session 28*
- **HNSW**: a fast index structure vector databases use to find nearest neighbours without checking every vector. *Session 13*
- **Hugging Face**: the main hub for open models and datasets, and the `transformers` library. *Session 23*
- **Hybrid search**: combining keyword search (BM25) and vector search, usually merged with RRF. *Sessions 13, 30*

## I
- **Inference**: using a trained model to produce an answer (as opposed to training it). *Session 7*
- **Inpainting**: regenerating only a masked part of an image. *Session 24*
- **Instruct model**: a base model further trained to follow instructions and chat. *Session 7*

## J
- **JSON mode (structured output)**: forcing the model to reply in valid JSON that matches a schema. *Session 10*
- **Jailbreak**: a prompt that tries to make a model ignore its safety rules. *Session 28*
- **Judge (LLM-as-judge)**: using an LLM with a clear rubric to grade other answers. *Session 27*

## K
- **KV cache**: stored attention keys and values from earlier tokens, so generation doesn't recompute them. *Sessions 6, 23*

## L
- **LangGraph**: a framework that builds agents as graphs of nodes (steps) and edges (what runs next), with saved state. *Session 16*
- **Latency**: how long a response takes; "time to first token" is what users feel most. *Sessions 11, 29*
- **Lethal trifecta**: private data + untrusted content + a way to send data out; together they make prompt injection dangerous. *Session 28*
- **Live API (realtime API)**: an open connection to a speech-native model that streams spoken answers back in about a second. *Session 25*
- **LLM (Large Language Model)**: a very large neural network trained on text to predict the next token. *Sessions 1, 7*
- **LLMOps**: running LLM apps in production: monitoring, tracing, evals, versioning and cost control. *Session 29*
- **Logits**: the raw scores a model gives every possible next token, before softmax turns them into probabilities. *Session 2*
- **LoRA (Low-Rank Adaptation)**: fine-tuning by training two small matrices per layer while the original weights stay frozen. *Session 21*
- **Loss**: a number measuring how wrong the model's predictions are; training tries to make it smaller. *Session 2*
- **LSTM**: a recurrent network with gates that decide what to remember and forget. *Session 5*

## M
- **MCP (Model Context Protocol)**: an open standard for connecting AI apps to tools and data through "servers". *Session 19*
- **Memory (agent memory)**: what an assistant keeps between turns: the chat history, summaries, or saved notes. *Sessions 1, 12, 18*
- **Mixture of Experts (MoE)**: a model with many sub-networks where only a few are used for each token, so it is big but cheap to run. *Sessions 6, 8*
- **Multimodal**: a model that works with more than one kind of input or output: text, images, audio, video. *Sessions 11, 25*
- **MRR (Mean Reciprocal Rank)**: how high the first correct result is ranked, averaged over questions (1.0 = always first). *Session 15 (used again in 30)*

## N
- **Neural network**: layers of simple units (neurons) with adjustable weights that together learn patterns from data. *Session 3*
- **Next-token prediction**: the single task an LLM is trained on: guess the next piece of text. *Session 7*

## O
- **Ollama**: a free tool that downloads and runs open models on your own computer. *Session 23*
- **OpenTelemetry (OTel)**: the open standard for traces, metrics and logs; its GenAI conventions name LLM-call attributes. *Session 29*
- **Overfitting**: when a model memorises its training data and does badly on new data. *Sessions 3, 20*

## P
- **Parameters (weights)**: the learned numbers inside a model; "7B" means 7 billion of them. *Sessions 3, 7*
- **PEFT (Parameter-Efficient Fine-Tuning)**: fine-tuning only a small part of a model (like LoRA) to save memory. *Session 21*
- **Perplexity**: how "surprised" a model is by a text; lower means it predicts the text better. *Session 7*
- **PII (Personally Identifiable Information)**: data that identifies a person: email, phone, Aadhaar, PAN... *Session 28*
- **Pretraining**: the first, huge training stage on general text, where the model learns language and facts. *Session 7*
- **Prompt**: the input text you give a model: instructions, context, examples and the question. *Session 9*
- **Prompt chaining**: splitting a task into several smaller prompts, each using the previous output. *Session 10*
- **Prompt engineering**: writing clear, structured prompts that reliably get the result you want. *Sessions 9, 10*
- **Prompt injection**: hidden or malicious instructions in content (a web page, an email) that try to hijack the model. *Session 28*

## Q
- **QLoRA**: LoRA on top of a base model loaded in 4-bit, so large models can be fine-tuned on one GPU. *Session 21*
- **Quantization**: storing weights with fewer bits (8-bit, 4-bit) to shrink a model and run it on smaller hardware. *Sessions 21, 23*
- **Query rewriting**: turning a follow-up question ("and sick days?") into a standalone search query. *Session 15*

## R
- **RAG (Retrieval-Augmented Generation)**: first retrieve relevant passages from your documents, then let the model answer from them. *Sessions 14, 15*
- **Rate limit**: the maximum number of requests (or tokens) a provider allows per minute or day. *Sessions 11, 29*
- **ReAct**: an agent pattern that alternates Reasoning and Acting (tool calls). *Session 18*
- **Reasoning model**: a model trained to think step by step (with hidden "thinking tokens") before answering. *Sessions 10, 22*
- **Recall@k**: the share of questions for which the right passage appears in the top k results. *Session 15 (used again in 30)*
- **Reranking**: re-scoring retrieved passages with a more precise model and keeping only the best. *Session 15*
- **Reward model**: a model trained to score answers the way humans would prefer them. *Session 22*
- **RLHF (Reinforcement Learning from Human Feedback)**: aligning a model using human preference judgments and reinforcement learning. *Session 22*
- **RLVR (RL with verifiable rewards)**: reinforcement learning where code checks the answer (maths, tests) instead of humans. *Session 22*
- **RNN (Recurrent Neural Network)**: a network that reads a sequence one step at a time, carrying a hidden state. *Session 5*
- **RRF (Reciprocal Rank Fusion)**: a simple way to merge several ranked lists by adding 1/(60 + rank) per list. *Session 13*

## S
- **Sampling**: picking the next token at random according to its probability, instead of always the top one. *Sessions 1, 2*
- **Scaling laws**: the observed rule that models get predictably better with more parameters, data and compute. *Session 7*
- **Self-attention**: attention where the tokens of one sequence look at each other. *Session 6*
- **Semantic search**: searching by meaning (embeddings) instead of exact words. *Sessions 4, 13*
- **SFT (Supervised Fine-Tuning)**: fine-tuning on example input/output pairs. *Session 20*
- **Softmax**: turns a list of scores into probabilities that add up to 1. *Session 2*
- **Span**: one timed step inside a trace (for example "retrieve" or "chat gemini-..."). *Session 29*
- **SSE (Server-Sent Events)**: a simple way for a web server to stream text to the browser piece by piece. *Session 29*
- **Streaming**: showing the model's answer as it is generated instead of waiting for the whole reply. *Session 11*
- **Streamlit**: a Python library for building web apps in a few lines; used for the course's chat UIs. *Sessions 14, 29, 30*
- **System prompt**: instructions that set the model's role and rules for the whole conversation. *Sessions 1, 9*

## T
- **Table-aware chunking**: turning each table row into its own chunk that repeats the column names, so retrieval keeps the structure. *Session 15*
- **Temperature**: a setting that controls randomness: low = focused and repeatable, high = varied and creative. *Sessions 1, 2*
- **Thinking tokens**: hidden reasoning tokens a model writes before its answer; they are billed as output. *Session 10*
- **Token**: a small piece of text (often part of a word) that models read and write; also the unit of billing. *Session 4*
- **Tokenizer**: the tool that splits text into tokens and turns them into numbers. *Session 4*
- **Tool use (function calling)**: the model asks your code to run a function (weather, calculator, search) and uses the result. *Session 17*
- **Top-p (nucleus sampling)**: sampling only from the smallest set of tokens whose probabilities add up to p. *Session 11*
- **Trace**: the full record of one request through an app, as a tree of timed spans. *Session 29*
- **Transformer**: the neural-network architecture behind modern LLMs, built on self-attention. *Session 6*

## U
- **Upsert**: insert a record, or update it if its ID already exists (vector databases). *Session 13*

## V
- **VAE (Variational Autoencoder)**: a network that compresses data into a small "latent" space and can generate new samples from it. *Session 24*
- **Vector database**: a database that stores embeddings and finds the nearest ones quickly (Chroma, pgvector, Pinecone...). *Session 13*
- **vLLM**: a fast server for running open models on GPUs, with an OpenAI-compatible API. *Session 23*

## W
- **Weights**: see *Parameters*.
- **Whisper**: OpenAI's open-source speech-to-text model. *Session 25*
- **Workflow (vs agent)**: a fixed sequence of LLM steps that your code controls, such as routing, parallel checks or critique loops. *Session 18*

## Z
- **Zero-shot**: asking the model to do a task with no examples in the prompt. *Session 10*
