"""
train_ppo.py — Mining Shuttle RL Training with google/flan-t5-small
====================================================================
flan-t5-small is an encoder-decoder model trained on instruction following.
It understands numeric state and structured commands much better than GPT-2.
Training uses episode-level REINFORCE with frozen encoder layers for stability.
"""

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer

from env.shuttle_env import ShuttleEnv


# ── Config ────────────────────────────────────────────────────────────────
MODEL_ID       = "google/flan-t5-small"
TASK_NAME      = "medium"
TRAIN_EPISODES = 600
EVAL_EPISODES  = 8
OUTPUT_DIR     = Path("trained_flan_model")
BEST_DIR       = Path("best_flan_model")
LOG_FILE       = Path("reward_logs.json")

# Exploration schedule
EPSILON_START  = 0.5
EPSILON_END    = 0.05
EPSILON_DECAY  = 0.982   # reaches 0.05 by episode ~180

# Temperature schedule
TEMP_START     = 1.5
TEMP_END       = 0.7
TEMP_DECAY     = 0.988

# RL
GAMMA          = 0.99    # discount factor
LR             = 3e-4    # learning rate — flan-t5 needs slightly higher LR
MAX_GRAD_NORM  = 0.5     # gradient clipping
REWARD_SCALE   = 900.0   # normalise rewards to [-1, 1] range


# ── Prompt ────────────────────────────────────────────────────────────────

def state_to_prompt(state):
    """
    Natural language prompt — flan-t5 understands instructions,
    so describe the situation clearly in words not just numbers.
    """
    speed       = state["speed"]
    target      = state["target_speed"]
    limit       = state["speed_limit"]
    dist_goal   = state["distance_to_goal"]
    worker_dist = state["nearest_worker_dist"]
    in_zone     = state["worker_in_zone"]
    steps_left  = state["steps_remaining"]

    # Describe speed in words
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

    # Describe worker situation in words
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

    # Describe goal distance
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


def sample_random_action():
    # Weighted — bias away from brake-only which causes no progress
    return random.choices(
        ["accelerate", "brake", "maintain"],
        weights=[0.4, 0.2, 0.4]
    )[0]


# ── Policy inference ──────────────────────────────────────────────────────

def get_action_and_logprob(model, tokenizer, state, device,
                            temperature=1.0, greedy=False):
    """
    Run flan-t5 forward pass and return chosen action + log probability.
    Log probability is needed for REINFORCE gradient computation.
    """
    prompt = state_to_prompt(state)

    # Encode input
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=256,
        truncation=True,
        padding=True,
    ).to(device)

    # Encode the three possible actions as decoder targets
    actions      = ["accelerate", "brake", "maintain"]
    action_ids   = [
        tokenizer(a, return_tensors="pt").input_ids[0].to(device)
        for a in actions
    ]

    if greedy:
        # At eval time — just generate greedily
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        return text_to_action(text), None

    # At train time — compute log prob for each action and sample
    model.eval()
    action_logprobs = []

    with torch.no_grad():
        for a_ids in action_ids:
            decoder_input = torch.zeros(
                (1, 1), dtype=torch.long, device=device
            )
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                decoder_input_ids=decoder_input,
            )
            # logits shape: [1, 1, vocab_size]
            logits = out.logits[0, 0]
            first_token = a_ids[0]
            logprob = F.log_softmax(logits / temperature, dim=-1)[first_token]
            action_logprobs.append(logprob)

    model.train()

    # Stack and sample from distribution
    logprobs_tensor = torch.stack(action_logprobs)
    probs           = torch.exp(logprobs_tensor)
    probs           = probs / probs.sum()  # renormalise

    chosen_idx    = torch.multinomial(probs, 1).item()
    chosen_action = actions[chosen_idx]
    chosen_logprob = logprobs_tensor[chosen_idx]

    return chosen_action, chosen_logprob


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate_policy(model, tokenizer, env, device, episodes=EVAL_EPISODES):
    episode_rewards = []
    model.eval()
    for _ in range(episodes):
        state        = env.reset()
        total_reward = 0.0
        done         = False
        while not done:
            action, _ = get_action_and_logprob(
                model, tokenizer, state, device, greedy=True
            )
            state, reward, done, _ = env.step(action)
            total_reward += reward
        episode_rewards.append(total_reward)
    model.train()
    return episode_rewards


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print(f"Loading {MODEL_ID}...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_ID)
    model     = T5ForConditionalGeneration.from_pretrained(MODEL_ID)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = model.to(device)

    # ── Freeze encoder, only train decoder + lm_head ──────────────────────
    # flan-t5 encoder already understands language — no need to retrain it.
    # Only the decoder needs to learn which action to output.
    for param in model.encoder.parameters():
        param.requires_grad = False

    # Unfreeze last 2 decoder blocks only for stability
    for param in model.decoder.parameters():
        param.requires_grad = False
    for block in model.decoder.block[-2:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.lm_head.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} "
          f"({100*trainable/total:.1f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAIN_EPISODES, eta_min=1e-5
    )

    env = ShuttleEnv(task_name=TASK_NAME)

    # --- Baseline ---
    print("\nEvaluating random baseline...")
    baseline_rewards = []
    for _ in range(EVAL_EPISODES):
        state        = env.reset()
        total_reward = 0.0
        done         = False
        while not done:
            action       = sample_random_action()
            state, reward, done, _ = env.step(action)
            total_reward += reward
        baseline_rewards.append(total_reward)
    baseline_mean = sum(baseline_rewards) / len(baseline_rewards)
    print(f"Baseline mean reward: {baseline_mean:.2f}")

    # --- Training ---
    print(f"\nTraining for {TRAIN_EPISODES} episodes...\n")

    train_episode_rewards = []
    epsilon               = EPSILON_START
    temperature           = TEMP_START
    best_reward           = float("-inf")

    for ep in range(1, TRAIN_EPISODES + 1):
        state        = env.reset()
        done         = False
        total_reward = 0.0

        # Collect full episode
        log_probs    = []   # log probabilities of chosen actions
        step_rewards = []   # raw reward at each step

        while not done:
            if random.random() < epsilon:
                # Random action — no gradient
                action   = sample_random_action()
                log_prob = None
            else:
                action, log_prob = get_action_and_logprob(
                    model, tokenizer, state, device, temperature=temperature
                )

            state, reward, done, _ = env.step(action)
            total_reward          += reward

            if log_prob is not None:
                log_probs.append(log_prob)
                step_rewards.append(reward)

        # ── REINFORCE update ──────────────────────────────────────────────
        if log_probs:
            # Compute discounted returns
            returns = []
            G = 0.0
            for r in reversed(step_rewards):
                G = r + GAMMA * G
                returns.insert(0, G)

            returns_tensor = torch.tensor(
                returns, dtype=torch.float32, device=device
            )

            # Normalise returns for variance reduction
            if returns_tensor.std() > 1e-8:
                returns_tensor = (
                    (returns_tensor - returns_tensor.mean())
                    / (returns_tensor.std() + 1e-8)
                )
            else:
                returns_tensor = returns_tensor / REWARD_SCALE

            # Policy gradient loss: -log_prob * return
            # Negative because we maximise reward (minimise negative reward)
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            for lp, G_t in zip(log_probs, returns_tensor):
                loss = loss + (-lp * G_t)
            loss = loss / len(log_probs)  # mean over steps

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                MAX_GRAD_NORM
            )
            optimizer.step()

        scheduler.step()

        # Decay exploration
        epsilon     = max(EPSILON_END,  epsilon     * EPSILON_DECAY)
        temperature = max(TEMP_END,     temperature * TEMP_DECAY)

        train_episode_rewards.append(total_reward)

        # Save best checkpoint
        if total_reward > best_reward:
            best_reward = total_reward
            BEST_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(BEST_DIR))
            tokenizer.save_pretrained(str(BEST_DIR))

        if ep % 10 == 0 or ep == 1:
            recent = train_episode_rewards[-10:]
            recent_mean = sum(recent) / len(recent)
            print(
                f"Episode {ep:04d}/{TRAIN_EPISODES}  "
                f"reward={total_reward:8.2f}  "
                f"recent_mean={recent_mean:8.2f}  "
                f"best={best_reward:8.2f}  "
                f"eps={epsilon:.3f}  temp={temperature:.2f}"
            )

    # --- Final evaluation ---
    print("\nEvaluating trained model...")
    trained_rewards = evaluate_policy(model, tokenizer, env, device)
    trained_mean    = sum(trained_rewards) / len(trained_rewards)
    improvement     = ((trained_mean - baseline_mean) / max(abs(baseline_mean), 1)) * 100

    print(f"Trained mean reward : {trained_mean:.2f}")
    print(f"Baseline mean reward: {baseline_mean:.2f}")
    print(f"Improvement         : {improvement:+.1f}%")
    print(f"Best episode reward : {best_reward:.2f}")

    # --- Save ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    logs = {
        "baseline_rewards":      baseline_rewards,
        "train_episode_rewards": train_episode_rewards,
        "trained_rewards":       trained_rewards,
        "best_reward":           best_reward,
        "improvement_pct":       round(improvement, 2),
    }
    LOG_FILE.write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"\nSaved final model → {OUTPUT_DIR}")
    print(f"Saved best model  → {BEST_DIR}")
    print(f"Saved logs        → {LOG_FILE}")


if __name__ == "__main__":
    main()