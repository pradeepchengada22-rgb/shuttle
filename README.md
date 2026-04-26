# RLVR Mining Shuttle (Hackathon Submission)

Safety-first reinforcement learning environment for an autonomous mining shuttle.
The agent must transport ore quickly without putting workers at risk.

## Problem

Underground shuttle control has a real trade-off:
- Move fast enough to keep throughput high.
- Never endanger workers in tunnel lanes.
- Stay stable (avoid aggressive speed spikes).

This repo demonstrates an RLVR setup where the model learns from environment rewards and PPO updates.

## Environment Design

Core environment is in `env/shuttle_env.py` with a standard RL interface:
- `reset()` initializes a new episode and worker layout for the chosen task.
- `step(action)` advances physics by one tick and returns `(state, reward, done, info)`.
- `get_metrics()` provides final grading metrics for evaluation.

Actions:
- `accelerate`
- `brake`
- `maintain`

Observation state includes:
- position, speed, target_speed, speed_limit
- distance_to_goal
- nearest_worker_dist, worker_in_zone
- tunnel_grade, visibility, steps_remaining

## Reward and Grading Logic (Safety > Efficiency)

The reward is a weighted combination of three components:
- Safety (weight 0.60)
- Efficiency (weight 0.25)
- Progress (weight 0.15)

Safety has strict priority by design:
- Collision triggers a large negative penalty and immediate termination.
- Unsafe fast driving near workers applies additional penalties.
- Safe behavior keeps safety reward high, enabling strong combined reward.

Why this is convincing:
- A policy cannot score high by being fast alone; safety dominates the reward.
- "Safe and fast" produces the best return because efficiency/progress amplify safety-positive trajectories.
- This mirrors real mining operations where safety is non-negotiable and speed is secondary.

Episode score metrics are computed in `env/grader.py`:
- `progress_score`
- `safety_score`
- `efficiency_score`
- `final_score` (weighted score used for grading)

## PPO Training Flow (TRL)

`train_ppo.py` runs a full RLVR loop:
1. `state -> prompt`
2. model generates action text
3. action is parsed and sent to `env.step()`
4. reward is returned by environment
5. `PPOTrainer.step()` updates policy

It logs:
- baseline rewards (pre-training random policy)
- rewards per training episode
- trained policy rewards (post-training eval)

Outputs:
- `reward_logs.json`
- `trained_ppo_model/`

## Run End-to-End

```bash
pip install -r requirements.txt
python run_env.py
python train_ppo.py
python plot_rewards.py
```

Expected generated artifacts:
- `reward_logs.json`
- `trained_ppo_model/`
- `results.png`

## Folder Structure

```text
mining_shuttle/
├── env/
│   ├── grader.py
│   ├── shuttle_env.py
│   └── tasks.py
├── run_env.py
├── train_ppo.py
├── plot_rewards.py
├── requirements.txt
└── README.md
```
