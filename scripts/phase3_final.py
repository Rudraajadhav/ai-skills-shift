"""
=================================================================
THE AI SKILLS SHIFT — Phase 3: FINAL Pipeline
=================================================================
4 Models: Groq (LLaMA 3.3 70B), Mistral Large, Qwen 2.5 72B, Gemini 2.5 Flash

  export GROQ_API_KEY="your-key"
  export MISTRAL_API_KEY="your-key"
  export HF_TOKEN="your-key"
  export GOOGLE_API_KEY="your-key"
  python3 phase3_final.py
=================================================================
"""

import os, json, csv, time, sys
from datetime import datetime

try:
    from openai import OpenAI
except ImportError:
    os.system("pip install openai --break-system-packages -q 2>/dev/null || pip install openai -q")
    from openai import OpenAI

try:
    from mistralai.client import Mistral
except ImportError:
    os.system("pip install mistralai --break-system-packages -q 2>/dev/null || pip install mistralai -q")
    from mistralai.client import Mistral

try:
    import google.genai as genai
except ImportError:
    os.system("pip install google-genai --break-system-packages -q 2>/dev/null || pip install google-genai -q")
    import google.genai as genai

TASK_FILE = "benchmarks/task_battery.json"
RESULTS_FILE = "benchmarks/llm_responses_final.csv"
PROGRESS_FILE = "benchmarks/progress_final.json"

SYSTEM_PROMPT = """You are being evaluated on your ability to perform a specific workforce skill. 
Answer the task to the best of your ability. Be thorough but concise. 
If the task asks for a specific format (e.g., number of sentences, steps), follow it precisely.
Do not explain that you are an AI or add disclaimers about your limitations."""


def clean(text):
    if not text:
        return ""
    return text.encode("ascii", errors="ignore").decode("ascii").strip()


def call_groq(prompt):
    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    r = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        max_tokens=1000, temperature=0.3
    )
    return clean(r.choices[0].message.content)


def call_mistral(prompt):
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    r = client.chat.complete(
        model="mistral-large-latest",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        max_tokens=1000, temperature=0.3
    )
    return clean(r.choices[0].message.content)


def call_qwen(prompt):
    client = OpenAI(api_key=os.environ["HF_TOKEN"], base_url="https://router.huggingface.co/v1")
    r = client.chat.completions.create(
        model="Qwen/Qwen2.5-72B-Instruct",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        max_tokens=1000, temperature=0.3
    )
    return clean(r.choices[0].message.content)


def call_gemini(prompt):
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    r = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{SYSTEM_PROMPT}\n\n{prompt}"
    )
    return clean(r.text)


MODELS = {
    "groq":    {"fn": call_groq,    "name": "LLaMA 3.3 70B (Groq)", "provider": "Groq",        "origin": "US (Meta)",       "license": "Open-source",  "env": "GROQ_API_KEY",    "rate": 2.5},
    "mistral": {"fn": call_mistral, "name": "Mistral Large",        "provider": "Mistral AI",   "origin": "France",          "license": "Closed-source","env": "MISTRAL_API_KEY", "rate": 1.5},
    "qwen":    {"fn": call_qwen,    "name": "Qwen 2.5 72B",        "provider": "HuggingFace",  "origin": "China (Alibaba)", "license": "Open-source",  "env": "HF_TOKEN",        "rate": 2.5},
    "gemini":  {"fn": call_gemini,  "name": "Gemini 2.5 Flash",     "provider": "Google",       "origin": "US (Google)",     "license": "Closed-source","env": "GOOGLE_API_KEY",  "rate": 2.0},
}


def main():
    print("=" * 60)
    print("THE AI SKILLS SHIFT — Phase 3 FINAL Pipeline")
    print("=" * 60)
    print()
    print("  1. LLaMA 3.3 70B   via Groq        (Meta, US, open)")
    print("  2. Mistral Large    via Mistral AI   (France, closed)")
    print("  3. Qwen 2.5 72B    via HuggingFace  (Alibaba, China, open)")
    print("  4. Gemini 2.5 Flash via Google       (Google, US, closed)")
    print()

    # Check keys
    active = {}
    for key, m in MODELS.items():
        if os.environ.get(m["env"], ""):
            active[key] = m
            print(f"  [OK]   {m['name']:30s} — {m['env']} set")
        else:
            print(f"  [SKIP] {m['name']:30s} — {m['env']} not set")

    if not active:
        print("\n  No API keys found. Set them and rerun.")
        sys.exit(1)

    # Connectivity test
    print("\n  Testing each model...")
    failed = []
    for key, m in active.items():
        try:
            resp = m["fn"]("What is 2+2? Just the number.")
            print(f"  [PASS] {m['name']:30s} — '{resp[:20]}'")
            time.sleep(1)
        except Exception as e:
            print(f"  [FAIL] {m['name']:30s} — {str(e)[:80]}")
            failed.append(key)

    for k in failed:
        del active[k]

    if not active:
        print("\n  All models failed. Check keys and internet.")
        sys.exit(1)

    # Load tasks
    if not os.path.exists(TASK_FILE):
        print(f"\n  Run 'python3 task_battery.py' first!")
        sys.exit(1)

    with open(TASK_FILE) as f:
        tasks = json.load(f)
    print(f"\n  Tasks: {len(tasks)}")

    # Progress
    progress = {}
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            progress = json.load(f)

    # Init CSV
    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "task_id", "skill", "category", "difficulty",
                "model_name", "model_key", "provider", "origin", "license_type",
                "prompt_preview", "response", "response_length", "timestamp", "error"
            ])

    # Count remaining
    total = len(tasks) * len(active)
    done = sum(1 for t in tasks for k in active if f"{t['task_id']}_{k}" in progress)
    remaining = total - done

    print(f"  Models active: {len(active)}")
    print(f"  Total calls: {total}")
    print(f"  Done: {done}")
    print(f"  Remaining: {remaining}")

    if remaining == 0:
        print("\n  Everything done! Delete progress_final.json to rerun.")
        show_summary()
        return

    avg_rate = sum(active[k]["rate"] for k in active) / len(active)
    est = (remaining * avg_rate) / 60
    print(f"  ETA: ~{est:.0f} minutes")
    print(f"\n  Starting in 3s... (Ctrl+C saves progress)\n")
    time.sleep(3)

    ok = 0
    err = 0
    count = done
    t0 = time.time()

    for task in tasks:
        for key, m in active.items():
            pkey = f"{task['task_id']}_{key}"
            if pkey in progress:
                continue

            count += 1
            this_run = count - done
            elapsed = time.time() - t0
            eta = ((remaining - this_run) * elapsed / this_run) / 60 if this_run > 0 else est

            print(f"  [{count}/{total}] {task['skill'][:25]:25s} | {m['name'][:20]:20s} | {task['difficulty']:6s} | ETA: {eta:.0f}m", end="", flush=True)

            response = ""
            error = ""
            for attempt in range(3):
                try:
                    response = m["fn"](task["prompt"])
                    print(f" | OK ({len(response)} chars)")
                    ok += 1
                    break
                except KeyboardInterrupt:
                    print("\n\n  Stopped! Progress saved. Rerun to continue.")
                    with open(PROGRESS_FILE, "w") as f:
                        json.dump(progress, f)
                    sys.exit(0)
                except Exception as e:
                    error = str(e)[:200]
                    is_rate = any(x in error.lower() for x in ["rate", "429", "quota", "too many", "resource"])
                    wait = (20 if is_rate else 10) * (attempt + 1)
                    if attempt < 2:
                        print(f" | {'Rate limit' if is_rate else 'Error'}, wait {wait}s", end="", flush=True)
                        time.sleep(wait)
                    else:
                        print(f" | FAILED: {error[:50]}")
                        err += 1

            with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    task["task_id"], task["skill"], task["category"], task["difficulty"],
                    m["name"], key, m["provider"], m["origin"], m["license"],
                    clean(task["prompt"][:200]) + "...",
                    response[:2000], len(response), datetime.now().isoformat(),
                    error if not response else ""
                ])

            progress[pkey] = True
            if count % 10 == 0:
                with open(PROGRESS_FILE, "w") as f:
                    json.dump(progress, f)

            time.sleep(m["rate"])

    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f)

    mins = (time.time() - t0) / 60
    print(f"\n{'='*60}")
    print(f"DONE")
    print(f"{'='*60}")
    print(f"  Time: {mins:.1f} min | OK: {ok} | Failed: {err}")
    print(f"  Results: {RESULTS_FILE}")
    show_summary()


def show_summary():
    import pandas as pd
    df = pd.read_csv(RESULTS_FILE)
    print(f"\n  --- Summary ---")
    print(f"  Total: {len(df)} responses")
    for model in df["model_name"].unique():
        s = df[df["model_name"] == model]
        ok = (s["response_length"] > 0).sum()
        fail = (s["response_length"] == 0).sum()
        avg = s[s["response_length"] > 0]["response_length"].mean()
        print(f"    {model:30s}: {ok} OK, {fail} failed, avg {avg:.0f} chars")
    print(f"\n  Send {RESULTS_FILE} to Axiom for SAFI scoring.")


if __name__ == "__main__":
    main()
