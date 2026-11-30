# Getting Started: Run Your First AI Program (Complete Beginner Guide)

**Course:** Learning Generative AI in 30 Sessions, by Mohana Vamsi Chidipilli (MVC)

This guide takes you from an empty computer to your first AI program in about **30 minutes**. You don't need any programming experience. Do the steps in order and don't skip any.

| Step | What you'll do | Time |
|---|---|---|
| 1 | Install Python | 5 min |
| 2 | Install VS Code (the code editor) | 5 min |
| 3 | Get the course files and open them | 3 min |
| 4 | Run the setup script | 5 min |
| 5 | Get an API key and paste it into `.env` | 5 min |
| 6 | Check your setup | 1 min |
| 7 | Run your first AI program | 1 min |

---

## Step 1: Install Python

Python is the programming language all the course programs are written in.

**Windows**
1. Go to https://www.python.org/downloads/ and download **Python 3.12** ("Windows installer (64-bit)").
2. Run the installer. On the **first screen**, tick ✅ **"Add python.exe to PATH"**. This is the most important click in this guide.
3. Click **Install Now** and wait for "Setup was successful".

**macOS**
1. Go to https://www.python.org/downloads/ and download Python 3.12 for macOS.
2. Open the `.pkg` file and click through the installer.

**Linux (Ubuntu)**
```
sudo apt update && sudo apt install python3 python3-venv python3-pip
```

**Check it worked:** open a terminal and type the line below.
- On Windows: press the Windows key, type **PowerShell**, and press Enter.
- On macOS: open the **Terminal** app.

```
python --version          (on macOS/Linux type:  python3 --version)
```
You should see something like `Python 3.12.x` (3.10 or newer works). If you see an error, go to [Common problems](#common-problems).

## Step 2: Install VS Code

VS Code is a free editor for reading and running code.

1. Download it from https://code.visualstudio.com/ and install it with the default options.
2. Open VS Code. Click the **Extensions** icon on the left (four squares), search for **Python**, and install the extension from **Microsoft**.

## Step 3: Get the course files

The course lives in the GitHub repository **Learn_GenAI_MVC_2027** (the link is in the description of every video on the [MVC YouTube channel](https://www.youtube.com/@mohanavamsichidipilli)).

1. On the repository page, click the green **Code** button, then **Download ZIP**.
   *(If you know Git, you can run `git clone <repository link>` instead.)*
2. **Unzip** it somewhere easy, such as `Documents\Learn_GenAI_MVC_2027`.
   Inside you'll find `1_Handouts_PDF`, `2_Slides_PowerPoint`, `3_Python_Programs` and `4_Course_Notes_Markdown`.
   GitHub may name the unzipped folder `Learn_GenAI_MVC_2027-main`. That's fine.
3. In VS Code, choose **File > Open Folder...** and select the **`3_Python_Programs`** folder inside it.
4. Open a terminal inside VS Code with **Terminal > New Terminal**. A panel opens at the bottom.

The terminal is where you type commands. Its prompt should end with `3_Python_Programs`, for example `PS C:\Users\you\Documents\Learn_GenAI_MVC_2027\3_Python_Programs>`.

## Step 4: Run the setup script

This creates a private Python environment for the course (a folder called `.venv`) and installs everything the programs need.

**Windows**: type this in the VS Code terminal and press Enter:
```
powershell -ExecutionPolicy Bypass -File setup.ps1
```

**macOS / Linux:**
```
bash setup.sh
```

Wait until you see **"Setup finished!"**. It takes 2–5 minutes, and lots of text scrolling by is normal.

Now **activate** the environment. Do this every time you open a new terminal:

| System | Command |
|---|---|
| Windows | `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux | `source .venv/bin/activate` |

When it works, your prompt starts with **`(.venv)`**.

> **Tip:** VS Code may ask "We noticed a new environment was created. Do you want to select it?" Click **Yes**. VS Code will then activate it for you in new terminals.

The quick setup installs what you need for Sessions 1, 2 and 7–12. Before the later sessions, install the rest (10–20 minutes):
```
Windows:      powershell -ExecutionPolicy Bypass -File setup.ps1 -Full
macOS/Linux:  bash setup.sh --full
```

## Step 5: Get an API key and paste it into `.env`

An **API key** is like a password that lets your programs talk to an AI model. You need **at least one**. Each program comes in two versions: `..._gemini.py` and `..._openai.py`.

| | Google Gemini (start here) | OpenAI |
|---|---|---|
| Cost | Free tier: no credit card needed | Paid: add a few dollars of credit |
| Get the key | https://aistudio.google.com/apikey and click **Create API key** | https://platform.openai.com/api-keys and click **Create new secret key** |
| Limit to know about | The free tier allows only about **20 requests per day per model** | Pay per use, a few cents for a whole session |

Then:
1. In VS Code's file list, open the file **`.env`**. The setup script created it. If you can't see it, it's in the `3_Python_Programs` folder.
2. Paste your key right after the `=` sign, with **no spaces and no quotes**:
   ```
   GEMINI_API_KEY=AIzaSyYourKeyHere...
   ```
3. Save the file with **Ctrl+S** (**Cmd+S** on a Mac).

> 🔒 **Keep your key secret.** Never share it, never post it in comments, and never upload `.env` to GitHub. Anyone with your key can use your account.

## Step 6: Check your setup

```
python check_setup.py
```

Every line shows **[OK]**, **[WARN]** or **[FAIL]**, and every problem tells you how to fix it. When it says **"All good - you're ready!"**, test your key with one tiny request:

```
python check_setup.py --online
```

## Step 7: Run your first AI program 🎉

```
cd session_01_what_is_genai
python 01_first_call_gemini.py
```

(If you have an OpenAI key, run `python 01_first_call_openai.py`.)

You should see a short explanation of Generative AI written for a 10-year-old, followed by the number of tokens used. **Congratulations, you just ran your first AI program!**

Each session folder has a `README.md` with its programs in order. To go back to the main folder, type `cd ..`.

---

## Every day after this

1. Open the `3_Python_Programs` folder in VS Code.
2. Open a terminal and activate the environment (`.\.venv\Scripts\Activate.ps1`, or `source .venv/bin/activate`).
3. `cd` into the session folder and run its programs: `python <file name>.py`.

## Common problems

| What you see | What it means | Fix |
|---|---|---|
| `'python' is not recognized` / `command not found` | Python isn't installed, or "Add to PATH" wasn't ticked | Re-run the Python installer, choose **Modify**, and tick "Add Python to environment variables". Then **close and reopen** VS Code. On Windows you can also try `py` instead of `python`. |
| Typing `python` opens the **Microsoft Store** | Windows' built-in shortcut is getting in the way | Install Python from python.org (Step 1), then **Settings > Apps > Advanced app settings > App execution aliases** and turn **off** "python.exe" and "python3.exe" |
| `running scripts is disabled on this system` | Windows blocks PowerShell scripts by default | Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and answer **Y** |
| `ModuleNotFoundError: No module named 'openai'` (or any name) | The environment isn't active, or the package isn't installed yet | Activate it (Step 4), check for `(.venv)` in the prompt. For later sessions run the **full** setup. |
| `[setup needed] GEMINI_API_KEY is not set` | No key in `.env` | Do Step 5 and **save** the file |
| `401` / `API key not valid` | Wrong or incomplete key | Copy the key again; no spaces, no quotes |
| `429 RESOURCE_EXHAUSTED` ("per day") | You used today's free requests (about 20) for that model | Each model has its **own** limit: change `GEMINI_MODEL=` in `.env` to another model (run `python check_setup.py --models` to see them), wait until tomorrow, or enable billing in Google AI Studio |
| `404 model not found` / "no longer available" | The provider renamed or retired a model | The message usually names the replacement. Put it in `.env` (for example `GEMINI_MODEL=...`). `python check_setup.py --models` lists the models your key can use. |
| `503` / "high demand" | The provider's servers are busy | Not your fault. Try again in a few minutes, or switch to another model |
| `insufficient_quota` (OpenAI) | No credit on your OpenAI account | Add credit at platform.openai.com > Billing |
| `SSL: CERTIFICATE_VERIFY_FAILED` or timeouts | A company or college network is blocking the connection | Try your home Wi-Fi or a phone hotspot, or ask your IT team |
| `No such file or directory` | You're in the wrong folder | `cd` into the session folder first. The prompt shows where you are. |
| Training programs are extremely slow | They need a GPU | Use Google Colab (free GPU). The session's README explains how. |
| A program is waiting and won't stop | Chat programs wait for your input | Type `quit`, or press **Ctrl+C** to stop any program |

Good news: for the common API problems above, the programs print a short **[problem] ... What it means ... How to fix**
box instead of a long error. Bugs in code you write yourself still show Python's normal error (the traceback):
read its **last line** first, it says what went wrong.

Still stuck? Run `python check_setup.py`, copy its output (it never shows your full key), and paste it in the comments of the matching video on the [MVC YouTube channel](https://www.youtube.com/@mohanavamsichidipilli).
