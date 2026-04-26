"""
evaluate_pipeline.py
====================
Full evaluation pipeline for the Mining Shuttle Flan-T5 agent.
Evaluates BEFORE training (untrained flan-t5-small)
and AFTER training (loaded from trained_flan_model/ or best_flan_model/).
Generates evaluation report + before_after_eval.png
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from env.shuttle_env import ShuttleEnv
from env.grader import compute_scores

# ── Config ────────────────────────────────────────────────────────────────
MODEL_ID       = "google/flan-t5-small"   # base model (before training)
TRAINED_DIR    = "trained_flan_model"     # saved after train_ppo.py
BEST_DIR       = "best_flan_model"        # best checkpoint saved during training
TASK_NAMES     = ["easy", "medium", "hard"]       # tasks to evaluate on
EVAL_EPISODES  = 10                       # episodes per task per agent
MAX_STEPS      = 60
REPORT_FILE    = Path("eval_report.json")
PLOT_FILE      = Path("before_after_eval.png")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# ── Prompt (mirrors train_ppo.py exactly) ─────────────────────────────────

def state_to_prompt(state):
    speed       = state["speed"]
    target      = state["target_speed"]
    limit       = state["speed_limit"]
    dist_goal   = state["distance_to_goal"]
    worker_dist = state["nearest_worker_dist"]
    in_zone     = state["worker_in_zone"]
    steps_left  = state.get("steps_remaining", MAX_STEPS)

    if speed < 1.0:
        speed_desc = "stopped"
    elif speed < target * 0.5:
        speed_desc = "moving slowly"
    elif speed < target * 0.9:
        speed_desc = "moving at moderate speed"
    elif speed <= limit:
        speed_desc = "moving at good speed"
    else:
        speed_desc = "moving too fast, over the speed limit"

    if in_zone:
        worker_desc = (
            f"WARNING: a worker is only {worker_dist:.1f} meters ahead. "
            "You must slow down immediately to avoid collision."
        )
    elif worker_dist > 0 and worker_dist < 30:
        worker_desc = (
            f"A worker is {worker_dist:.1f} meters ahead. "
            "Prepare to slow down soon."
        )
    else:
        worker_desc = "No workers nearby. Tunnel is clear ahead."

    if dist_goal < 10:
        goal_desc = "You are very close to the goal. Prepare to stop."
    elif dist_goal < 50:
        goal_desc = f"The goal is {dist_goal:.0f} meters ahead."
    else:
        goal_desc = f"The goal is {dist_goal:.0f} meters away. Keep moving."

    return (
        f"You are controlling a mining shuttle in a tunnel.\n"
        f"Current situation: the shuttle is {speed_desc} at {speed:.1f} m/s. "
        f"Target speed is {target:.1f} m/s and speed limit is {limit:.1f} m/s.\n"
        f"{worker_desc}\n"
        f"{goal_desc}\n"
        f"You have {steps_left} steps remaining.\n"
        f"What should the shuttle do? "
        f"Choose one action: accelerate, brake, or maintain."
    )


def text_to_action(text):
    text = text.lower().strip()
    if "accelerate" in text:
        return "accelerate"
    if "brake" in text:
        return "brake"
    return "maintain"


# ── Helpers ───────────────────────────────────────────────────────────────

def make_model_policy(model, tokenizer):
    """Returns a greedy policy function that uses the given Flan-T5 model."""
    def policy(state):
        prompt = state_to_prompt(state)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=256,
            truncation=True,
            padding=True,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        return text_to_action(text)
    return policy


def random_policy(_state):
    return random.choice(["accelerate", "brake", "maintain"])


# ── Core evaluation function ───────────────────────────────────────────────

def evaluate_agent(policy_fn, task_name, episodes=EVAL_EPISODES):
    """Run N episodes and collect detailed metrics."""
    env = ShuttleEnv(task_name=task_name, max_steps=MAX_STEPS)
    results = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        actions_taken = []
        done = False

        while not done:
            action = policy_fn(state)
            actions_taken.append(action)
            state, reward, done, _ = env.step(action)
            total_reward += reward

        metrics = env.get_metrics()
        scores  = compute_scores(metrics)

        results.append({
            "episode":          ep + 1,
            "total_reward":     round(total_reward, 2),
            "success":          metrics["success"],
            "collision":        metrics["collision"],
            "near_misses":      metrics["near_miss_count"],
            "speed_violations": metrics["speed_limit_violations"],
            "steps":            metrics["steps"],
            "score":            scores["score"],
            "level":            scores["level"],
            "safety":           scores["safety"],
            "efficiency":       scores["efficiency"],
            "adaptability":     scores["adaptability"],
            "goal":             scores["goal"],
            "actions": {
                "accelerate": actions_taken.count("accelerate"),
                "brake":      actions_taken.count("brake"),
                "maintain":   actions_taken.count("maintain"),
            },
        })

    return results


def summarise(results):
    rewards     = [r["total_reward"] for r in results]
    scores      = [r["score"]        for r in results]
    successes   = [r["success"]      for r in results]
    collisions  = [r["collision"]    for r in results]
    near_misses = [r["near_misses"]  for r in results]
    levels      = [r["level"]        for r in results]

    return {
        "mean_reward":     round(float(np.mean(rewards)), 2),
        "std_reward":      round(float(np.std(rewards)), 2),
        "min_reward":      round(float(np.min(rewards)), 2),
        "max_reward":      round(float(np.max(rewards)), 2),
        "mean_score":      round(float(np.mean(scores)), 3),
        "success_rate":    round(sum(successes) / len(successes) * 100, 1),
        "collision_rate":  round(sum(collisions) / len(collisions) * 100, 1),
        "avg_near_misses": round(float(np.mean(near_misses)), 2),
        "mean_level":      round(float(np.mean(levels)), 2),
        "level_dist":      {str(i): levels.count(i) for i in range(1, 6)},
    }


# ── Resolve which trained directory to load ────────────────────────────────

def resolve_trained_dir():
    """
    Prefer trained_flan_model/ (final), fall back to best_flan_model/ (best
    checkpoint), return None if neither exists.
    """
    for d in [TRAINED_DIR, BEST_DIR]:
        p = Path(d)
        if p.exists():
            print(f"  Found trained model at: {p}")
            return p
    return None


# ── Run all evaluations ────────────────────────────────────────────────────

print("\n" + "="*55)
print("  MINING SHUTTLE — EVALUATION PIPELINE  (Flan-T5)")
print("="*55)

# Load tokenizer (shared)
print(f"\nLoading tokenizer from {MODEL_ID}...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_ID)

all_results = {}

for task in TASK_NAMES:
    print(f"\n{'─'*55}")
    print(f"  Task: {task.upper()}")
    print(f"{'─'*55}")
    task_results = {}

    # 1. Random baseline
    print(f"  [1/3] Evaluating RANDOM agent on '{task}'...")
    t0 = time.time()
    raw = evaluate_agent(random_policy, task)
    task_results["random"] = {"episodes": raw, "summary": summarise(raw)}
    sm = task_results["random"]["summary"]
    print(f"        mean reward={sm['mean_reward']:.2f}  "
          f"success={sm['success_rate']}%  ({time.time()-t0:.1f}s)")

    # 2. Untrained Flan-T5 (before training)
    print(f"  [2/3] Evaluating UNTRAINED Flan-T5 on '{task}'...")
    t0 = time.time()
    base_model = T5ForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    base_model.eval()
    base_policy = make_model_policy(base_model, tokenizer)
    raw = evaluate_agent(base_policy, task)
    task_results["before"] = {"episodes": raw, "summary": summarise(raw)}
    sm = task_results["before"]["summary"]
    print(f"        mean reward={sm['mean_reward']:.2f}  "
          f"success={sm['success_rate']}%  ({time.time()-t0:.1f}s)")
    del base_model

    # 3. Trained Flan-T5 (after training)
    trained_path = resolve_trained_dir()
    if trained_path:
        print(f"  [3/3] Evaluating TRAINED Flan-T5 from '{trained_path}' on '{task}'...")
        t0 = time.time()
        trained_model = T5ForConditionalGeneration.from_pretrained(
            str(trained_path)
        ).to(device)
        trained_model.eval()
        trained_policy = make_model_policy(trained_model, tokenizer)
        raw = evaluate_agent(trained_policy, task)
        task_results["after"] = {"episodes": raw, "summary": summarise(raw)}
        sm = task_results["after"]["summary"]
        print(f"        mean reward={sm['mean_reward']:.2f}  "
              f"success={sm['success_rate']}%  ({time.time()-t0:.1f}s)")
        del trained_model
    else:
        print(
            f"  [3/3] SKIPPED — neither '{TRAINED_DIR}' nor '{BEST_DIR}' found. "
            "Run train_ppo.py first."
        )
        task_results["after"] = None

    all_results[task] = task_results

# Save report
REPORT_FILE.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
print(f"\nSaved report → {REPORT_FILE}")


# ── Plotting ───────────────────────────────────────────────────────────────

n_tasks = len(TASK_NAMES)
agents  = ["random", "before", "after"]
labels  = ["Random\nBaseline", "Untrained\nFlan-T5\n(Before)", "Trained\nFlan-T5\n(After)"]
colors  = ["tomato", "orange", "steelblue"]

fig = plt.figure(figsize=(34, 16))
fig.suptitle(
    "Mining Shuttle — Flan-T5 Evaluation: Before vs After Training",
    fontsize=15, fontweight="bold", y=0.99,
)

gs = gridspec.GridSpec(
    3, n_tasks * 2,
    figure=fig,
    hspace=0.65,
    wspace=0.5,
    height_ratios=[1, 1, 1.4],
)

for ti, task in enumerate(TASK_NAMES):
    tr = all_results[task]
    summaries = [tr.get(a) and tr[a]["summary"] for a in agents]

    # ── Row 0: Mean reward comparison ────────────────────────────────────
    ax = fig.add_subplot(gs[0, ti*2 : ti*2+2])
    valid = [(l, s, c) for l, s, c in zip(labels, summaries, colors) if s]
    vlabels, vsumm, vcolors = zip(*valid)
    vals = [s["mean_reward"] for s in vsumm]
    stds = [s["std_reward"]  for s in vsumm]

    bars = ax.bar(vlabels, vals, color=vcolors, alpha=0.85, width=0.45)
    ax.errorbar(vlabels, vals, yerr=stds, fmt="none",
                color="black", capsize=7, linewidth=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 10,
                f"{val:.1f}", ha="center", va="bottom",
                fontweight="bold", fontsize=10)

    # Improvement arrow (random → after)
    if summaries[0] and summaries[2]:
        imp = (
            (summaries[2]["mean_reward"] - summaries[0]["mean_reward"])
            / max(abs(summaries[0]["mean_reward"]), 1) * 100
        )
        sign = "+" if imp >= 0 else ""
        ax.annotate(
            f"{sign}{imp:.1f}%",
            xy=(2, summaries[2]["mean_reward"]),
            xytext=(1.5, summaries[2]["mean_reward"] + max(vals) * 0.1),
            arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
            color="green", fontsize=9, fontweight="bold", ha="center",
        )

    ax.set_title(f"[{task.upper()}] Mean Reward", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Total Reward")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(bottom=0)

    # ── Row 1: Success & collision rates ─────────────────────────────────
    ax2 = fig.add_subplot(gs[1, ti*2])
    success_vals   = [s["success_rate"]   if s else 0 for s in summaries]
    collision_vals = [s["collision_rate"] if s else 0 for s in summaries]
    x = np.arange(len(labels))
    w = 0.35
    ax2.bar(x - w/2, success_vals,   width=w, color="mediumseagreen", alpha=0.85, label="Success %")
    ax2.bar(x + w/2, collision_vals, width=w, color="tomato",         alpha=0.85, label="Collision %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_title(f"[{task.upper()}] Success vs Collision", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 115)
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3, axis="y")
    for xi, (sv, cv) in enumerate(zip(success_vals, collision_vals)):
        ax2.text(xi - w/2, sv + 2, f"{sv:.0f}%", ha="center", fontsize=7, color="darkgreen")
        ax2.text(xi + w/2, cv + 2, f"{cv:.0f}%", ha="center", fontsize=7, color="darkred")

    # ── Row 1: Sub-scores bar ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, ti*2+1])
    sub_keys   = ["safety", "efficiency", "adaptability", "goal"]
    sub_labels = ["Safety", "Efficiency", "Adapt.", "Goal"]
    x2    = np.arange(len(sub_keys))
    bar_w = 0.25
    for i, (agent, color, label) in enumerate(zip(agents, colors, labels)):
        s = summaries[i]
        if not s:
            continue
        ep_list  = tr[agent]["episodes"]
        sub_vals = [np.mean([e[k] for e in ep_list]) for k in sub_keys]
        ax3.bar(x2 + (i - 1) * bar_w, sub_vals, width=bar_w,
                color=color, alpha=0.8, label=label.replace("\n", " "))
    ax3.set_xticks(x2)
    ax3.set_xticklabels(sub_labels, fontsize=8)
    ax3.set_title(f"[{task.upper()}] Sub-scores (max 2.0 each)", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Mean Score")
    ax3.set_ylim(0, 2.4)
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3, axis="y")

# ── Row 2: Per-episode reward for medium task ─────────────────────────────
task_detail = "medium"
tr = all_results[task_detail]
ax_ep = fig.add_subplot(gs[2, :])

for agent, color, label in zip(agents, colors, labels):
    if not tr.get(agent):
        continue
    ep_rewards = [e["total_reward"] for e in tr[agent]["episodes"]]
    ep_nums    = list(range(1, len(ep_rewards) + 1))
    ax_ep.plot(ep_nums, ep_rewards, marker="o", color=color,
               linewidth=2, markersize=6,
               label=label.replace("\n", " "))
    ax_ep.axhline(np.mean(ep_rewards), color=color,
                  linewidth=1, linestyle="--", alpha=0.5)

ax_ep.set_title(
    f"[{task_detail.upper()}] Per-Episode Reward — All Three Agents",
    fontsize=11, fontweight="bold",
)
ax_ep.set_xlabel("Eval Episode")
ax_ep.set_ylabel("Total Reward")
ax_ep.legend(fontsize=9)
ax_ep.grid(True, alpha=0.3)
ax_ep.set_ylim(bottom=0)
ax_ep.set_xticks(range(1, EVAL_EPISODES + 1))

plt.savefig(str(PLOT_FILE), dpi=180, bbox_inches="tight")
print(f"Saved plot  → {PLOT_FILE}")
plt.show()

# ── Console summary ────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  FINAL EVALUATION SUMMARY")
print("="*55)
for task in TASK_NAMES:
    tr = all_results[task]
    print(f"\n  Task: {task.upper()}")
    print(f"  {'Agent':<22} {'Mean Reward':>12} {'Success%':>10} {'Collision%':>12} {'Level':>7}")
    print(f"  {'-'*65}")
    for agent, label in zip(agents, ["Random Baseline", "Untrained Flan-T5", "Trained Flan-T5 "]):
        s = tr.get(agent)
        if not s:
            print(f"  {label:<22} {'N/A':>12}")
            continue
        sm = s["summary"]
        print(
            f"  {label:<22} {sm['mean_reward']:>12.2f} "
            f"{sm['success_rate']:>9.1f}% "
            f"{sm['collision_rate']:>11.1f}% "
            f"{sm['mean_level']:>7.2f}"
        )