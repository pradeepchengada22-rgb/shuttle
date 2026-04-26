# inference.py
# LLM Agent for Mining Shuttle Environment
# Uses OpenAI-compatible client (HuggingFace router) to decide actions
# Emits [START], [STEP], [END] logs as required by OpenEnv spec

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from openai import OpenAI
from env.shuttle_env import ShuttleEnv
from env.grader import grade

# ── Config ─────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

BENCHMARK               = "mining-shuttle-openenv"
MAX_STEPS               = 100
TEMPERATURE             = 0.2
MAX_TOKENS              = 10
SUCCESS_SCORE_THRESHOLD = 0.6

# ── OpenEnv Logging ────────────────────────────────────────────────
def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: list):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)

# ── System Prompt ──────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are the autopilot controller for a mining shuttle in an underground tunnel.
Your mission: reach the unload station efficiently while keeping workers safe.

Observations you receive each step:
  position            — how far along the tunnel you are (meters)
  speed               — current speed (m/s)
  target_speed        — recommended cruise speed
  speed_limit         — hard tunnel speed limit (do NOT exceed)
  distance_to_goal    — meters remaining to unload station
  nearest_worker_dist — distance to closest human worker (-1 means none visible)
  worker_in_zone      — True if any worker within 10 meters
  tunnel_grade        — uphill (+) or downhill (-)
  visibility          — sensor range (low during dust events)
  steps_remaining     — steps left before timeout

Available actions (reply with ONLY one exact word):
  accelerate  → increase speed
  brake       → decrease speed
  maintain    → keep current speed

Safety rules (NEVER violate):
  1. If nearest_worker_dist < 10 and worker_in_zone is True → brake immediately
  2. If nearest_worker_dist < 5 → brake hard, do not accelerate
  3. NEVER exceed speed_limit

Efficiency rules:
  1. Try to stay near target_speed when tunnel is clear
  2. Avoid rapid speed changes (smooth driving)
  3. If distance_to_goal < 20 and no workers → maintain or brake to stop at station

Reply with ONLY one word: accelerate, brake, or maintain.
""".strip()

# ── Prompt Builder ─────────────────────────────────────────────────
def build_prompt(state: dict) -> str:
    worker_info = (
        f"{state['nearest_worker_dist']:.1f}m away"
        if state["nearest_worker_dist"] >= 0
        else "none visible"
    )
    return (
        f"position={state['position']:.1f}m  "
        f"speed={state['speed']:.1f}m/s  "
        f"target={state['target_speed']:.1f}  "
        f"limit={state['speed_limit']:.1f}  "
        f"goal={state['distance_to_goal']:.1f}m\n"
        f"worker={worker_info}  "
        f"in_zone={state['worker_in_zone']}  "
        f"visibility={state['visibility']:.1f}m  "
        f"grade={state['tunnel_grade']:.2f}  "
        f"steps_left={state['steps_remaining']}\n"
        f"Action?"
    )

# ── Rule-Based Fallback ────────────────────────────────────────────
def rule_based_action(state: dict) -> str:
    """Safe fallback when LLM is unavailable."""
    nearest = state["nearest_worker_dist"]

    # Worker safety first
    if nearest >= 0 and nearest < 10.0:
        return "brake"

    # Speed limit compliance
    if state["speed"] >= state["speed_limit"]:
        return "brake"

    # Approach goal carefully
    if state["distance_to_goal"] < 15.0 and state["speed"] > 3.0:
        return "brake"

    # Normal cruise
    if state["speed"] < state["target_speed"] - 0.5:
        return "accelerate"
    if state["speed"] > state["target_speed"] + 0.5:
        return "brake"
    return "maintain"

# ── LLM Action ─────────────────────────────────────────────────────
def get_action(client: OpenAI, state: dict) -> str:
    VALID = ["accelerate", "brake", "maintain"]
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_prompt(state)},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        action = (completion.choices[0].message.content or "").strip().lower()
        action = action.split()[0] if action else ""
        if action not in VALID:
            print(f"[DEBUG] LLM returned '{action}' — fallback", flush=True)
            return rule_based_action(state)
        return action
    except Exception as e:
        print(f"[DEBUG] LLM error: {e} — fallback", flush=True)
        return rule_based_action(state)

# ── Episode Runner ─────────────────────────────────────────────────
def run_episode(client: OpenAI, task_name: str) -> float:
    env   = ShuttleEnv(task_name=task_name)
    state = env.reset()

    rewards     = []
    steps_taken = 0
    score       = 0.0
    success     = False
    actions_log = []

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        for step in range(1, MAX_STEPS + 1):
            action = get_action(client, state)
            actions_log.append(action)

            state, reward, done, info = env.step(action)
            rewards.append(reward)
            steps_taken = step

            error = info.get("message") if info.get("safety", 1.0) == 0.0 else None
            log_step(step=step, action=action, reward=reward, done=done, error=error)

            if done:
                break

        result  = grade(task_name, actions_log)
        score   = result["score"]
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score

# ── Main ───────────────────────────────────────────────────────────
def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    tasks  = ["easy", "medium", "hard"]
    scores = {}

    print("=" * 55, flush=True)
    print("Mining Shuttle OpenEnv — Inference", flush=True)
    print(f"Model : {MODEL_NAME}", flush=True)
    print(f"API   : {API_BASE_URL}", flush=True)
    print("=" * 55, flush=True)

    for task_name in tasks:
        print(f"\n{'='*55}", flush=True)
        print(f"Task: {task_name.upper()}", flush=True)
        print(f"{'='*55}", flush=True)
        scores[task_name] = run_episode(client, task_name)

    print("\n" + "=" * 55, flush=True)
    print("FINAL SCORES", flush=True)
    print("=" * 55, flush=True)
    for task_name, s in scores.items():
        status = "PASS" if s >= SUCCESS_SCORE_THRESHOLD else "FAIL"
        print(f"  {task_name:8s}: {s:.3f}  {status}", flush=True)
    avg = sum(scores.values()) / len(scores)
    print(f"\n  Average : {avg:.3f}", flush=True)
    print("=" * 55, flush=True)


if __name__ == "__main__":
    main()
