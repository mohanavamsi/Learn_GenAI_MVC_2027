# ❓ Frequently Asked Questions

**Getting started:** [Is it free?](#is-this-course-really-free) · [Do I need to know programming?](#do-i-need-to-know-programming-or-maths) · [Where do I start?](#where-do-i-start) · [How long does it take?](#how-long-does-the-course-take) · [Which computer?](#which-computer-do-i-need)
**API keys and costs:** [Which key?](#which-api-key-should-i-get) · [How much does OpenAI cost?](#how-much-will-openai-cost-me) · [Free-tier limit](#i-hit-the-gemini-limit-429-what-now) · [Is my key safe?](#is-my-api-key-safe)
**Running the programs:** [Something went wrong](#a-program-shows-an-error) · [Model not found](#it-says-model-not-found-or-no-longer-available) · [No GPU](#i-dont-have-a-gpu) · [Office network](#nothing-connects-on-my-office-or-college-network)
**After the course:** [Certificate?](#do-i-get-a-certificate) · [Teach with it?](#can-i-use-the-material-to-teach) · [Where to ask](#where-can-i-ask-questions)

---

## Getting started

### Is this course really free?
Yes. The videos, handouts, slides and code are free. You can do every session at no cost: use the free Google
Gemini key for the AI programs, run the many programs that need no key at all, use Ollama for local models
(Session 23), and use Google Colab's free GPU for training (Sessions 20-24). OpenAI is optional and paid.

### Do I need to know programming or maths?
No for the start, yes a little along the way. If you have never coded, follow
[GETTING_STARTED.md](3_Python_Programs/GETTING_STARTED.md). It takes you from an empty computer to your first AI program.
Basic Python (variables, lists, functions, loops) makes everything easier; a free Python basics course alongside
Sessions 1-3 is a good idea. The maths in Sessions 2-6 is explained with pictures and analogies, and you can
understand the rest of the course without mastering it.

### Where do I start?
With the **Choose your path** table in the [main README](README.md#-choose-your-path): it tells beginners,
intermediate and advanced learners which sessions to start with and which to skim.

### How long does the course take?
30 sessions of about one hour of video. With the programs and homework, plan 2-3 hours per session: at 3 sessions
a week, about 10 weeks. Track your progress in [PROGRESS.md](PROGRESS.md).

### Which computer do I need?
Any Windows, macOS or Linux computer that runs Python 3.10 or newer. 8 GB RAM is enough for almost everything;
16 GB helps with local models (Session 23). You don't need a GPU (see [below](#i-dont-have-a-gpu)).

## API keys and costs

### Which API key should I get?
Start with **Google Gemini**: free, no credit card. Get it at https://aistudio.google.com/apikey. Every AI program
has a `_gemini.py` version. Add an OpenAI key later if you like; every program also has an `_openai.py` twin.

### How much will OpenAI cost me?
Usually a few cents per session with the default small model. Image generation (Session 24) and long agent runs
(Sessions 18-19) cost the most. Set a monthly budget limit in your OpenAI billing settings.

### I hit the Gemini limit (429). What now?
The free tier allows about **20 requests per day for each model**. Every session README shows roughly how many
requests it uses. Switch `GEMINI_MODEL` in `3_Python_Programs/.env` to another model, because each one has its own
daily limit. Run `python check_setup.py --models` to see them. Or wait until tomorrow.
[More tips](3_Python_Programs/README.md#5-working-on-the-gemini-free-tier).

### Is my API key safe?
It stays in `3_Python_Programs/.env` on your computer, and the course's `.gitignore` keeps that file out of Git.
Never paste your key into a video comment, a screenshot or code you share. If it leaks, delete it on the provider's
website and create a new one.

## Running the programs

### A program shows an error
For common problems (no key, daily limit, wrong model name, no internet) the programs print a short
**[problem] - What it means - How to fix** box: follow it. Otherwise:
1. Run `python check_setup.py` in the `3_Python_Programs` folder. It checks Python, packages and keys.
2. Read the **last line** of the error first; it usually says what went wrong.
3. Check the [Common problems table](3_Python_Programs/GETTING_STARTED.md#common-problems).

### It says "model not found" or "no longer available"
AI companies rename and retire models. Open `3_Python_Programs/.env` and change the model name, often to the
replacement named in the error message. `python check_setup.py --models` lists the names your key can use.

### I don't have a GPU
You don't need one for Sessions 1-19 and 25-30: they run on any laptop. For training and image generation
(Sessions 20-22 and 24) use **Google Colab**: free, in the browser, with a T4 GPU (Runtime > Change runtime type).
The local image programs have a no-GPU alternative too: `04_image_api_*.py`.

### Nothing connects on my office or college network
Company networks often block or inspect AI services (you may see `CERTIFICATE_VERIFY_FAILED` or timeouts).
Try your home Wi-Fi or a phone hotspot, or ask your IT team.

## After the course

### Do I get a certificate?
There is no official certificate. What employers value more is a **portfolio**: your capstone (Session 30) and
2-3 projects from the homework, on GitHub, each with a README, a demo and evaluation results. Session 30
explains how to present them.

### Can I use the material to teach?
Yes, for free teaching (classes, study groups, workshops), as long as you credit **Mohana Vamsi Chidipilli (MVC)**.
The code is MIT-licensed and can be used anywhere. The notes, handouts and slides are CC BY-NC 4.0: no selling and no
paid courses without permission. See [LICENSE-CONTENT.md](LICENSE-CONTENT.md).

### Where can I ask questions?
In the comments of the matching video on the [MVC YouTube channel](https://www.youtube.com/@mohanavamsichidipilli).
For setup problems, include the output of `python check_setup.py`. It never shows your full key.
