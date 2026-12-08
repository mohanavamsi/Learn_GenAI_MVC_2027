"""
Smoke test for the course programs - run by CI on every push.

  1. Compiles EVERY .py file (catches syntax errors anywhere).
  2. Runs the programs in OFFLINE_PROGRAMS (no API key, only requirements-basic.txt)
     and fails if any of them crashes or hangs.

Run:      python tools/smoke_test.py
Refresh:  python tools/smoke_test.py --discover   (tries every program, prints the ones
          that pass offline - paste them into OFFLINE_PROGRAMS)
          WARNING: --discover also runs the 00_make_* data generators, which rewrite
          committed sample files. Run `git status` afterwards and restore them.
          Keep only programs that work with requirements-basic.txt (CI installs only that).
"""
import os
import py_compile
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # 3_Python_Programs/
TIMEOUT = 120                                          # seconds per program

# Programs that need no API key, no GPU, no model download and no keyboard input.
OFFLINE_PROGRAMS = [
    "session_01_what_is_genai/exercises/homework_temperature.py",
    "session_02_ai_ml_dl_math/01_vectors_cosine.py",
    "session_02_ai_ml_dl_math/02_softmax_temperature.py",
    "session_02_ai_ml_dl_math/03_gradient_descent.py",
    "session_02_ai_ml_dl_math/04_sklearn_comparison.py",
    "session_02_ai_ml_dl_math/exercises/homework_two_features.py",
    "session_02_ai_ml_dl_math/exercises/solutions/homework_two_features.py",
    "session_03_neural_networks/01_single_neuron.py",
    "session_03_neural_networks/02_xor_numpy.py",
    "session_03_neural_networks/exercises/homework_dropout.py",
    "session_04_nlp_tokens_embeddings/01_bpe_from_scratch.py",
    "session_04_nlp_tokens_embeddings/02_tokenizers_tiktoken.py",
    "session_04_nlp_tokens_embeddings/exercises/homework_faq_search.py",
    "session_05_sequence_models/02_attention_intuition.py",
    "session_05_sequence_models/exercises/homework_gru.py",
    "session_06_transformers/exercises/homework_attention_target.py",
    "session_07_how_llms_are_trained/01_compute_calculator.py",
    "session_07_how_llms_are_trained/exercises/homework_cost.py",
    "session_07_how_llms_are_trained/exercises/solutions/homework_cost.py",
    "session_08_llm_landscape/exercises/homework_my_benchmark.py",
    "session_09_prompt_engineering/exercises/homework_rewrite_prompts.py",
    "session_10_advanced_prompting/exercises/homework_extract_receipts.py",
    "session_11_llm_apis/exercises/homework_streaming_chat.py",
    "session_12_tokens_context_cost/01_count_tokens_openai.py",
    "session_12_tokens_context_cost/exercises/homework_monthly_cost.py",
    "session_12_tokens_context_cost/exercises/solutions/homework_monthly_cost.py",
    "session_13_embeddings_vector_db/exercises/homework_notes_search.py",
    "session_14_rag_basics/exercises/homework_failure_analysis.py",
    "session_15_rag_advanced/01_chunking_strategies.py",
    "session_15_rag_advanced/exercises/homework_chunk_size.py",
    "session_16_frameworks/exercises/homework_compare.py",
    "session_17_tool_use/exercises/homework_todo_tool.py",
    "session_17_tool_use/tools.py",
    "session_18_ai_agents/exercises/homework_budget.py",
    "session_18_ai_agents/exercises/solutions/homework_budget.py",
    "session_19_multi_agent_mcp/exercises/homework_delete_note.py",
    "session_19_multi_agent_mcp/exercises/solutions/homework_delete_note.py",
    "session_20_fine_tuning_basics/exercises/homework_100_examples.py",
    "session_20_fine_tuning_basics/exercises/solutions/homework_100_examples.py",
    "session_21_lora_qlora/01_memory_math.py",
    "session_21_lora_qlora/exercises/homework_rank_compare.py",
    "session_21_lora_qlora/exercises/solutions/homework_rank_compare.py",
    "session_22_rlhf_dpo/03_bradley_terry.py",
    "session_22_rlhf_dpo/exercises/homework_principles.py",
    "session_22_rlhf_dpo/exercises/solutions/homework_principles.py",
    "session_23_local_models/05_memory_calculator.py",
    "session_23_local_models/exercises/homework_compare_local.py",
    "session_24_image_generation/exercises/homework_strength.py",
    "session_24_image_generation/exercises/solutions/homework_strength.py",
    "session_25_multimodal/exercises/homework_receipts.py",
    "session_26_code_generation/coder_tools.py",
    "session_26_code_generation/exercises/homework_new_task.py",
    "session_26_code_generation/exercises/solutions/homework_new_task.py",
    "session_27_evaluation/eval_data.py",
    "session_27_evaluation/exercises/homework_test_set.py",
    "session_27_evaluation/exercises/solutions/homework_test_set.py",
    "session_28_safety_security/03_pii_redaction.py",
    "session_28_safety_security/attack_data.py",
    "session_28_safety_security/exercises/homework_redteam.py",
    "session_29_deployment/exercises/homework_deploy.py",
    "session_29_deployment/exercises/solutions/homework_deploy.py",
]


def clean_env():
    """Blank the API keys (load_dotenv never overrides an existing variable),
    so a local .env cannot make a program look offline when it is not."""
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        env[key] = ""
    env["MPLBACKEND"] = "Agg"              # matplotlib: save, never open a window
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def compile_all():
    errors = []
    files = [p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts]
    for path in files:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as e:
            errors.append(f"{path.relative_to(ROOT)}: {e.msg}")
    print(f"Compiled {len(files)} files, {len(errors)} syntax errors")
    return errors


def run(rel_path):
    """Run one program from its own folder. Returns (ok, seconds, last output lines)."""
    path = ROOT / rel_path
    start = time.time()
    try:
        r = subprocess.run([sys.executable, path.name], cwd=path.parent, env=clean_env(),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT)
        ok, out = r.returncode == 0, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        ok, out = False, f"TIMEOUT after {TIMEOUT}s"
    return ok, time.time() - start, "\n".join(out.strip().splitlines()[-8:])


def main():
    failures = [f"SYNTAX  {e}" for e in compile_all()]

    if "--discover" in sys.argv:
        candidates = sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                            for p in ROOT.glob("session_*/**/*.py"))
        passing = []
        for rel in candidates:
            ok, secs, _ = run(rel)
            print(f"{'PASS' if ok else 'fail'}  {secs:5.1f}s  {rel}")
            if ok:
                passing.append(rel)
        print("\nOFFLINE_PROGRAMS = [\n" + "".join(f'    "{p}",\n' for p in passing) + "]")
        return 0

    for rel in OFFLINE_PROGRAMS:
        ok, secs, tail = run(rel)
        print(f"{'PASS' if ok else 'FAIL'}  {secs:5.1f}s  {rel}")
        if not ok:
            failures.append(f"RUN     {rel}\n        " + tail.replace("\n", "\n        "))

    if failures:
        print(f"\n{len(failures)} problem(s):\n" + "\n".join(failures))
        return 1
    print(f"\nAll good: {len(OFFLINE_PROGRAMS)} programs ran offline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
