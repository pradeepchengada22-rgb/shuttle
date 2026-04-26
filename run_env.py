import random

from env.shuttle_env import ShuttleEnv


def random_policy():
    return random.choice(["accelerate", "brake", "maintain"])


def run_episode(task_name="medium", max_steps=60):
    env = ShuttleEnv(task_name=task_name, max_steps=max_steps)
    state = env.reset()
    total_reward = 0.0

    print(f"Running environment simulation for task='{task_name}'")
    print("-" * 72)

    step_idx = 0
    done = False
    while not done:
        action = random_policy()
        state, reward, done, info = env.step(action)
        step_idx += 1
        total_reward += reward
        comps = info["reward_components"]
        print(
            f"step={step_idx:02d} action={action:10s} "
            f"reward={reward:+.3f} pos={state['position']:.1f} "
            f"speed={state['speed']:.1f} "
            f"(safety={comps['safety']:+.2f}, eff={comps['efficiency']:+.2f}, prog={comps['progress']:+.2f})"
        )

    metrics = env.get_metrics()
    print("-" * 72)
    print(f"Episode finished | total_reward={total_reward:.3f}")
    print(f"success={metrics['success']} collision={metrics['collision']}")
    print(
        f"distance={metrics['distance_covered']:.1f}/{metrics['tunnel_length']:.1f} "
        f"near_miss_count={metrics['near_miss_count']} speed_violations={metrics['speed_limit_violations']}"
    )


if __name__ == "__main__":
    run_episode()
