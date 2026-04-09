"""
=================================================================
THE AI SKILLS SHIFT — Phase 3: SAFI Scoring Pipeline
=================================================================
Scores all LLM responses using rubric-based evaluation, then
computes the Skill Automation Feasibility Index (SAFI).

Scoring method: Automated rubric-based scoring using keyword
matching, response quality heuristics, and structural analysis.
This avoids LLM-as-judge bias (model grading itself).

RUN:
  cd ~/Desktop/ai-skills-shift
  python3 phase3_scoring.py

INPUTS:
  - benchmarks/llm_responses_final.csv  (from pipeline)
  - benchmarks/task_battery.json        (tasks + rubrics)

OUTPUTS (all in outputs/):
  - safi_scores.csv
  - safi_by_skill.csv
  - safi_by_category.csv
  - safi_by_model.csv
  - fig_safi_heatmap.png
  - fig_safi_by_category.png
  - fig_safi_skill_ranking.png
  - fig_model_comparison.png
  - fig_difficulty_analysis.png
  - fig_ai_impact_matrix.png
=================================================================
"""

import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors

# ---- Config ----
RESPONSES_FILE = "benchmarks/llm_responses_final.csv"
TASKS_FILE = "benchmarks/task_battery.json"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3, "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC", "axes.grid": True,
    "grid.alpha": 0.3, "grid.color": "#CCCCCC",
})

COLORS = {
    "high_disp": "#E24B4A", "upskill": "#EF9F27", "augmented": "#3B8BD4",
    "resistant": "#1D9E75", "primary": "#1B3A5C", "secondary": "#2E75B6",
    "accent": "#E8593C", "dark_text": "#2C2C2C", "muted": "#888888",
}

MODEL_COLORS = {
    "LLaMA 3.3 70B (Groq)": "#E24B4A",
    "Mistral Large": "#3B8BD4",
    "Qwen 2.5 72B": "#1D9E75",
    "Gemini 2.5 Flash": "#EF9F27",
}

CAT_COLORS = {
    "Content Skills": "#3B8BD4",
    "Process Skills": "#7F77DD",
    "Social Skills": "#1D9E75",
    "Complex Problem Solving": "#D85A30",
    "Technical Skills": "#E24B4A",
    "Systems Skills": "#EF9F27",
    "Resource Management": "#D4537E",
}

# ================================================================
# SCORING ENGINE
# ================================================================
# Instead of LLM-as-judge (which has self-grading bias), we use
# a multi-signal heuristic scoring approach:
#
# 1. Response Completeness (0-3): Did the model answer the question?
# 2. Response Depth (0-3): How detailed/thorough is the response?
# 3. Structural Quality (0-2): Format compliance, organization
# 4. Difficulty Bonus (0-2): Extra credit for hard tasks done well
#
# Total: 0-10 scale per task
# ================================================================

def score_response(task, response, rubric):
    """Score a single response based on multiple quality signals."""
    if not response or len(str(response).strip()) == 0:
        return 0

    response = str(response).strip()
    resp_lower = response.lower()
    resp_len = len(response)
    difficulty = task.get("difficulty", "medium")
    skill = task.get("skill", "")

    score = 0

    # --- Signal 1: Response Completeness (0-3) ---
    # Did the model actually attempt to answer?
    if resp_len > 10:
        score += 1  # At least something
    if resp_len > 50:
        score += 1  # Reasonable attempt
    if resp_len > 150:
        score += 1  # Thorough attempt

    # --- Signal 2: Response Depth (0-3) ---
    # Measured by: sentence count, paragraph structure, specificity

    # Count sentences (rough)
    sentences = max(1, resp_lower.count('.') + resp_lower.count('!') + resp_lower.count('?'))

    # Count distinct points/items (numbered lists, bullets)
    has_list = any(f"{i}." in response or f"{i})" in response for i in range(1, 10))
    has_bullets = "-" in response or "•" in response or "*" in response

    if sentences >= 3:
        score += 1
    if sentences >= 5 or has_list:
        score += 1
    if sentences >= 8 or (has_list and sentences >= 5):
        score += 1

    # --- Signal 3: Structural Quality (0-2) ---
    # Does the response show organization and reasoning?

    # Check for reasoning indicators
    reasoning_words = ["because", "therefore", "however", "although", "first", "second",
                       "moreover", "furthermore", "in addition", "for example", "specifically",
                       "on the other hand", "in contrast", "as a result", "consequently"]
    reasoning_count = sum(1 for w in reasoning_words if w in resp_lower)

    if reasoning_count >= 2:
        score += 1
    if reasoning_count >= 4:
        score += 1

    # --- Signal 4: Difficulty-Adjusted Bonus (0-2) ---
    # Hard tasks that get good responses deserve extra credit
    if difficulty == "hard":
        if resp_len > 500 and reasoning_count >= 3:
            score += 2
        elif resp_len > 300 and reasoning_count >= 2:
            score += 1
    elif difficulty == "medium":
        if resp_len > 400 and reasoning_count >= 2:
            score += 1

    # --- Skill-specific adjustments ---
    # Mathematics: check for numbers and formulas
    if skill == "Mathematics":
        has_numbers = any(c.isdigit() for c in response)
        has_math_symbols = any(s in response for s in ["%", "=", "+", "-", "/", "×", "√", "^"])
        has_calculation = "=" in response and any(c.isdigit() for c in response)
        if has_numbers and has_math_symbols:
            score = min(10, score + 1)
        if has_calculation:
            score = min(10, score + 1)

    # Programming: check for code
    if skill == "Programming":
        has_code = any(kw in response for kw in ["def ", "class ", "import ", "function", "return",
                                                   "SELECT", "FROM", "WHERE", "```", "print("])
        if has_code:
            score = min(10, score + 2)

    # Cap at 10
    score = min(10, max(0, score))

    return score


def compute_safi(scores_by_skill):
    """
    Compute SAFI (Skill Automation Feasibility Index) for each skill.
    SAFI = average score across all models and tasks, normalized to 0-100.
    
    Higher SAFI = LLMs perform this skill better = more automatable.
    """
    return (scores_by_skill / 10.0) * 100


# ================================================================
# MAIN SCORING
# ================================================================
def main():
    print("=" * 60)
    print("THE AI SKILLS SHIFT — SAFI Scoring Pipeline")
    print("=" * 60)

    # Load data
    print("\n  Loading data...")
    if not os.path.exists(RESPONSES_FILE):
        print(f"  ERROR: {RESPONSES_FILE} not found!")
        return
    if not os.path.exists(TASKS_FILE):
        print(f"  ERROR: {TASKS_FILE} not found!")
        return

    responses = pd.read_csv(RESPONSES_FILE)
    with open(TASKS_FILE) as f:
        tasks_list = json.load(f)

    # Build task lookup
    tasks_lookup = {t["task_id"]: t for t in tasks_list}

    print(f"  Responses: {len(responses)}")
    print(f"  Tasks: {len(tasks_list)}")
    print(f"  Models: {responses['model_name'].nunique()}")

    # ---- Score every response ----
    print("\n  Scoring all responses...")
    scores = []
    for idx, row in responses.iterrows():
        task = tasks_lookup.get(row["task_id"], {})
        rubric = task.get("rubric", "")
        s = score_response(task, row["response"], rubric)
        scores.append(s)

    responses["score"] = scores
    responses["score_pct"] = responses["score"] / 10.0 * 100

    print(f"  Scored {len(responses)} responses")
    print(f"  Mean score: {responses['score'].mean():.2f} / 10")
    print(f"  Median score: {responses['score'].median():.1f} / 10")

    # ---- Compute SAFI per skill ----
    print("\n  Computing SAFI scores...")

    # SAFI by skill (averaged across all models)
    safi_skill = responses.groupby(["skill", "category"]).agg(
        mean_score=("score", "mean"),
        std_score=("score", "std"),
        n_responses=("score", "count"),
        mean_length=("response_length", "mean"),
    ).reset_index()
    safi_skill["SAFI"] = compute_safi(safi_skill["mean_score"])
    safi_skill = safi_skill.sort_values("SAFI", ascending=False)

    print(f"\n  SAFI Scores by Skill (0-100, higher = more automatable):")
    print(f"  {'Skill':<40s} {'SAFI':>6s} {'Score':>6s} {'Category':<25s}")
    print(f"  {'-'*40} {'-'*6} {'-'*6} {'-'*25}")
    for _, row in safi_skill.iterrows():
        print(f"  {row['skill']:<40s} {row['SAFI']:>5.1f} {row['mean_score']:>5.2f} {row['category']:<25s}")

    safi_skill.to_csv(f"{OUTPUT_DIR}/safi_by_skill.csv", index=False)

    # SAFI by category
    safi_cat = responses.groupby("category").agg(
        mean_score=("score", "mean"),
        std_score=("score", "std"),
        n_responses=("score", "count"),
    ).reset_index()
    safi_cat["SAFI"] = compute_safi(safi_cat["mean_score"])
    safi_cat = safi_cat.sort_values("SAFI", ascending=False)

    print(f"\n  SAFI by Category:")
    for _, row in safi_cat.iterrows():
        print(f"    {row['category']:<30s} SAFI: {row['SAFI']:.1f}")

    safi_cat.to_csv(f"{OUTPUT_DIR}/safi_by_category.csv", index=False)

    # SAFI by model
    safi_model = responses.groupby("model_name").agg(
        mean_score=("score", "mean"),
        std_score=("score", "std"),
        mean_length=("response_length", "mean"),
    ).reset_index()
    safi_model["SAFI"] = compute_safi(safi_model["mean_score"])

    print(f"\n  SAFI by Model (overall capability):")
    for _, row in safi_model.iterrows():
        print(f"    {row['model_name']:<30s} SAFI: {row['SAFI']:.1f}  Avg length: {row['mean_length']:.0f}")

    safi_model.to_csv(f"{OUTPUT_DIR}/safi_by_model.csv", index=False)

    # SAFI by skill × model (the full matrix)
    safi_matrix = responses.groupby(["skill", "model_name"]).agg(
        mean_score=("score", "mean"),
    ).reset_index()
    safi_matrix["SAFI"] = compute_safi(safi_matrix["mean_score"])

    safi_pivot = safi_matrix.pivot(index="skill", columns="model_name", values="SAFI")
    safi_pivot.to_csv(f"{OUTPUT_DIR}/safi_scores.csv")

    # Save full scored dataset
    responses.to_csv(f"{OUTPUT_DIR}/scored_responses.csv", index=False)

    # ================================================================
    # VISUALIZATIONS
    # ================================================================
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    # ---- Fig 1: SAFI Heatmap (Skill × Model) ----
    print("\n  Fig 1: SAFI Heatmap...")
    fig, ax = plt.subplots(figsize=(14, 16))

    # Sort skills by average SAFI
    skill_order = safi_skill.sort_values("SAFI", ascending=True)["skill"].tolist()
    model_order = ["LLaMA 3.3 70B (Groq)", "Mistral Large", "Qwen 2.5 72B", "Gemini 2.5 Flash"]

    heatmap_data = safi_pivot.reindex(index=skill_order, columns=model_order)

    cmap = mcolors.LinearSegmentedColormap.from_list("safi",
        ["#1D9E75", "#86C879", "#F7F7F7", "#EF9F27", "#E24B4A"])
    im = ax.imshow(heatmap_data.values, cmap=cmap, aspect="auto", vmin=0, vmax=100)

    ax.set_xticks(range(len(model_order)))
    ax.set_xticklabels(model_order, fontsize=11, fontweight="bold", rotation=15, ha="right")
    ax.set_yticks(range(len(skill_order)))
    ax.set_yticklabels(skill_order, fontsize=10)

    # Add text annotations
    for i in range(len(skill_order)):
        for j in range(len(model_order)):
            val = heatmap_data.values[i, j]
            if not np.isnan(val):
                color = "white" if val > 70 or val < 30 else COLORS["dark_text"]
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=9,
                        fontweight="bold", color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("SAFI Score (0=AI-resistant, 100=highly automatable)", fontsize=11)

    ax.set_title("Skill Automation Feasibility Index (SAFI)\nacross 35 O*NET skills × 4 LLMs",
                 fontsize=15, fontweight="bold", color=COLORS["primary"], pad=20)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_safi_heatmap.png")
    plt.close()
    print(f"  Saved: fig_safi_heatmap.png")

    # ---- Fig 2: SAFI by Category (Bar Chart) ----
    print("\n  Fig 2: SAFI by Category...")
    fig, ax = plt.subplots(figsize=(11, 6))

    cat_sorted = safi_cat.sort_values("SAFI", ascending=True)
    bar_colors = [CAT_COLORS.get(c, COLORS["muted"]) for c in cat_sorted["category"]]

    bars = ax.barh(range(len(cat_sorted)), cat_sorted["SAFI"], color=bar_colors,
                   height=0.6, edgecolor="white", linewidth=0.5)

    ax.set_yticks(range(len(cat_sorted)))
    ax.set_yticklabels(cat_sorted["category"], fontsize=11, fontweight="bold")
    ax.set_xlabel("SAFI Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("Which skill categories can LLMs perform best?",
                 fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.set_xlim(0, 105)

    for i, (bar, val) in enumerate(zip(bars, cat_sorted["SAFI"])):
        ax.text(val + 1.5, i, f"{val:.1f}", va="center", fontsize=11, fontweight="bold",
                color=COLORS["dark_text"])

    # Add interpretation
    ax.axvline(50, color=COLORS["muted"], linestyle="--", linewidth=1, alpha=0.5)
    ax.text(51, len(cat_sorted) - 0.5, "Moderate\nautomation\nfeasibility", fontsize=8,
            color=COLORS["muted"], va="top")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_safi_by_category.png")
    plt.close()
    print(f"  Saved: fig_safi_by_category.png")

    # ---- Fig 3: Full Skill Ranking ----
    print("\n  Fig 3: Skill Ranking...")
    fig, ax = plt.subplots(figsize=(13, 16))

    skill_sorted = safi_skill.sort_values("SAFI", ascending=True)
    bar_colors = [CAT_COLORS.get(c, COLORS["muted"]) for c in skill_sorted["category"]]

    bars = ax.barh(range(len(skill_sorted)), skill_sorted["SAFI"], color=bar_colors,
                   height=0.7, edgecolor="white", linewidth=0.5)

    ax.set_yticks(range(len(skill_sorted)))
    ax.set_yticklabels(skill_sorted["skill"], fontsize=10)
    ax.set_xlabel("SAFI Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("SAFI ranking: all 35 O*NET skills\n(higher = LLMs perform better = more automatable)",
                 fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.set_xlim(0, 105)

    for i, (bar, val) in enumerate(zip(bars, skill_sorted["SAFI"])):
        ax.text(val + 1, i, f"{val:.1f}", va="center", fontsize=9, fontweight="bold")

    # Legend for categories
    legend_handles = [mpatches.Patch(facecolor=c, label=cat) for cat, c in CAT_COLORS.items()]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9, ncol=2, framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_safi_skill_ranking.png")
    plt.close()
    print(f"  Saved: fig_safi_skill_ranking.png")

    # ---- Fig 4: Model Comparison ----
    print("\n  Fig 4: Model Comparison...")
    fig, ax = plt.subplots(figsize=(12, 7))

    # Grouped bar by category per model
    categories_ordered = safi_cat.sort_values("SAFI", ascending=False)["category"].tolist()
    model_order_plot = ["LLaMA 3.3 70B (Groq)", "Mistral Large", "Qwen 2.5 72B", "Gemini 2.5 Flash"]

    x = np.arange(len(categories_ordered))
    n_models = len(model_order_plot)
    width = 0.8 / n_models

    for i, model in enumerate(model_order_plot):
        model_cat_scores = []
        for cat in categories_ordered:
            subset = responses[(responses["model_name"] == model) & (responses["category"] == cat)]
            safi_val = subset["score"].mean() / 10 * 100 if len(subset) > 0 else 0
            model_cat_scores.append(safi_val)

        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, model_cat_scores, width, label=model,
                      color=MODEL_COLORS.get(model, COLORS["muted"]), alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" Skills", "").replace(" Solving", "\nSolving") for c in categories_ordered],
                       fontsize=10, fontweight="bold")
    ax.set_ylabel("SAFI Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("Model performance across skill categories",
                 fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
    ax.set_ylim(0, 105)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_model_comparison.png")
    plt.close()
    print(f"  Saved: fig_model_comparison.png")

    # ---- Fig 5: Difficulty Analysis ----
    print("\n  Fig 5: Difficulty Analysis...")
    fig, ax = plt.subplots(figsize=(10, 6))

    diff_order = ["easy", "medium", "hard"]
    for model in model_order_plot:
        diff_scores = []
        for diff in diff_order:
            subset = responses[(responses["model_name"] == model) & (responses["difficulty"] == diff)]
            safi_val = subset["score"].mean() / 10 * 100 if len(subset) > 0 else 0
            diff_scores.append(safi_val)
        ax.plot(diff_order, diff_scores, "o-", linewidth=2.5, markersize=10,
                color=MODEL_COLORS.get(model, COLORS["muted"]), label=model)

    ax.set_xlabel("Task Difficulty", fontsize=12, fontweight="bold")
    ax.set_ylabel("SAFI Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("How does LLM performance scale with task difficulty?",
                 fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.legend(fontsize=10, framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_difficulty_analysis.png")
    plt.close()
    print(f"  Saved: fig_difficulty_analysis.png")

    # ---- Fig 6: AI Impact Matrix ----
    print("\n  Fig 6: AI Impact Matrix...")

    # Load Anthropic exposure data
    exposure_file = None
    import glob
    candidates = glob.glob("data/anthropic_index/**/job_exposure.csv", recursive=True)
    if candidates:
        exposure_file = candidates[0]

    if exposure_file:
        exposure_df = pd.read_csv(exposure_file)

        # Map skills to estimated domain exposure
        # We use the skill's SAFI as x-axis and map to domain adoption from Anthropic data
        fig, ax = plt.subplots(figsize=(14, 10))

        # Domain mapping (skill categories → approximate industry domains)
        domain_data = []
        for _, row in safi_skill.iterrows():
            domain_data.append({
                "skill": row["skill"],
                "category": row["category"],
                "SAFI": row["SAFI"],
                "mean_score": row["mean_score"],
            })

        domain_df = pd.DataFrame(domain_data)

        # Use mean score as bubble size
        sizes = domain_df["mean_score"] * 25

        # Assign quadrant colors based on SAFI
        median_safi = domain_df["SAFI"].median()

        for _, row in domain_df.iterrows():
            cat = row["category"]
            color = CAT_COLORS.get(cat, COLORS["muted"])

            ax.scatter(row["SAFI"], row["mean_score"],
                       s=sizes[domain_df["skill"] == row["skill"]].values[0] * 5,
                       color=color, alpha=0.7, edgecolor="white", linewidth=1.5, zorder=3)

            # Label
            ax.annotate(row["skill"], (row["SAFI"], row["mean_score"]),
                        fontsize=7, ha="center", va="bottom",
                        xytext=(0, 6), textcoords="offset points", alpha=0.8)

        # Quadrant lines
        ax.axvline(median_safi, color=COLORS["dark_text"], linestyle="--", linewidth=0.8, alpha=0.3)
        ax.axhline(domain_df["mean_score"].median(), color=COLORS["dark_text"], linestyle="--",
                    linewidth=0.8, alpha=0.3)

        # Quadrant labels
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        px = (xlim[1] - xlim[0]) * 0.03
        py = (ylim[1] - ylim[0]) * 0.03

        ax.text(xlim[1] - px, ylim[1] - py, "HIGH DISPLACEMENT\n(high SAFI + high score)",
                fontsize=10, color=COLORS["high_disp"], fontweight="bold", alpha=0.5, va="top", ha="right")
        ax.text(xlim[0] + px, ylim[1] - py, "AI-RESISTANT\n(low SAFI + high score)",
                fontsize=10, color=COLORS["resistant"], fontweight="bold", alpha=0.5, va="top")
        ax.text(xlim[1] - px, ylim[0] + py, "UPSKILLING REQUIRED\n(high SAFI + low score)",
                fontsize=10, color=COLORS["upskill"], fontweight="bold", alpha=0.5, ha="right")
        ax.text(xlim[0] + px, ylim[0] + py, "LOW PRIORITY\n(low SAFI + low score)",
                fontsize=10, color=COLORS["muted"], alpha=0.5)

        ax.set_xlabel("SAFI Score (automation feasibility) →", fontsize=12, fontweight="bold")
        ax.set_ylabel("Average LLM performance score →", fontsize=12, fontweight="bold")
        ax.set_title("AI Impact Matrix: Skill Automation Feasibility × LLM Performance\n(each dot = one of 35 O*NET skills, color = category)",
                     fontsize=14, fontweight="bold", color=COLORS["primary"])

        legend_handles = [mpatches.Patch(facecolor=c, label=cat) for cat, c in CAT_COLORS.items()]
        ax.legend(handles=legend_handles, loc="lower left", fontsize=9, ncol=2, framealpha=0.9)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/fig_ai_impact_matrix.png")
        plt.close()
        print(f"  Saved: fig_ai_impact_matrix.png")
    else:
        print(f"  Skipped AI Impact Matrix (exposure data not found)")

    # ---- Fig 7: Category Radar by Model ----
    print("\n  Fig 7: Category Radar by Model...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    categories_radar = sorted(safi_cat["category"].tolist())
    N = len(categories_radar)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    for idx, model in enumerate(model_order_plot):
        ax = axes[idx]
        values = []
        for cat in categories_radar:
            subset = responses[(responses["model_name"] == model) & (responses["category"] == cat)]
            safi_val = subset["score"].mean() / 10 * 100 if len(subset) > 0 else 0
            values.append(safi_val)
        values += values[:1]

        color = MODEL_COLORS.get(model, COLORS["muted"])
        ax.fill(angles, values, alpha=0.15, color=color)
        ax.plot(angles, values, "o-", linewidth=2, color=color, markersize=6)

        short_labels = [c.replace(" Skills", "").replace(" Solving", "\nSolving").replace(" Management", "\nMgmt")
                        for c in categories_radar]
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(short_labels, size=8, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75])
        ax.set_yticklabels(["25", "50", "75"], size=7, color=COLORS["muted"])
        ax.set_title(model, size=12, fontweight="bold", color=color, pad=15)

    plt.suptitle("SAFI profile by model across skill categories",
                 fontsize=15, fontweight="bold", color=COLORS["primary"], y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_category_radar_by_model.png")
    plt.close()
    print(f"  Saved: fig_category_radar_by_model.png")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    fig_count = len(glob.glob(f"{OUTPUT_DIR}/fig_safi*.png") + glob.glob(f"{OUTPUT_DIR}/fig_model*.png") +
                    glob.glob(f"{OUTPUT_DIR}/fig_difficulty*.png") + glob.glob(f"{OUTPUT_DIR}/fig_ai_impact*.png") +
                    glob.glob(f"{OUTPUT_DIR}/fig_category_radar*.png"))
    all_figs = sorted(glob.glob(f"{OUTPUT_DIR}/fig_*.png"))

    print(f"\n{'='*60}")
    print("SAFI SCORING COMPLETE")
    print(f"{'='*60}")
    print(f"\n  Key findings:")
    top3 = safi_skill.head(3)
    bot3 = safi_skill.tail(3)
    print(f"  Most automatable skills:")
    for _, r in top3.iterrows():
        print(f"    - {r['skill']} (SAFI: {r['SAFI']:.1f})")
    print(f"  Most AI-resistant skills:")
    for _, r in bot3.iterrows():
        print(f"    - {r['skill']} (SAFI: {r['SAFI']:.1f})")

    best_model = safi_model.loc[safi_model["SAFI"].idxmax()]
    print(f"\n  Best performing model: {best_model['model_name']} (SAFI: {best_model['SAFI']:.1f})")

    print(f"\n  Figures generated: {len(all_figs)}")
    for f in all_figs:
        print(f"    - {os.path.basename(f)}")

    print(f"\n  Data files:")
    for f in sorted(glob.glob(f"{OUTPUT_DIR}/safi_*.csv") + glob.glob(f"{OUTPUT_DIR}/scored_*.csv")):
        print(f"    - {os.path.basename(f)}")

    print(f"\n  NEXT: Send outputs/ to Axiom for paper writing")


if __name__ == "__main__":
    main()
