# server.py
# FastAPI server — exposes Mining Shuttle Environment as HTTP API
# Follows OpenEnv standard: /reset, /step, /state, /score, /tasks

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
import json
from env.shuttle_env import ShuttleEnv
from env.grader import compute_scores

app = FastAPI(
    title="Mining Shuttle OpenEnv",
    description=(
        "RL environment simulating an autonomous shuttle vehicle in an underground "
        "mine tunnel. The agent must balance delivery speed, worker safety, and "
        "smooth driving across three difficulty levels."
    ),
    version="1.0.0",
)

# In-memory env store keyed by task_name
envs: dict = {}

static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/sim", response_class=HTMLResponse)
def get_sim():
    with open(os.path.join(static_dir, "index.html"), encoding="utf-8") as f:
        return f.read()


class ResetRequest(BaseModel):
    task_name: Optional[str] = "easy"
    custom_worker_positions: Optional[list] = None


class StepRequest(BaseModel):
    action: Optional[str] = None
    actions_dict: Optional[dict] = None
    task_name: Optional[str] = "medium"


class FeedbackRequest(BaseModel):
    trajectory: list
    human_rewards: dict # shuttle_id -> multi-criteria feedback score
    task_name: str


@app.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    data = request.dict()
    with open("human_feedback.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")
    return {"status": "success"}

@app.get("/get_pending_review")
def get_pending_review():
    if os.path.exists("pending_review.json"):
        with open("pending_review.json", "r") as f:
            try:
                return json.load(f)
            except:
                return {"status": "none"}
    return {"status": "none"}

class ReviewScore(BaseModel):
    score: float

@app.post("/submit_review_score")
def submit_review_score(req: ReviewScore):
    with open("human_score.txt", "w") as f:
        f.write(str(req.score))
    return {"status": "success"}


@app.get("/")
def root():
    return {
        "name":    "Mining Shuttle OpenEnv",
        "version": "1.0.0",
        "tasks":   ["easy", "medium", "hard"],
        "actions": ["accelerate", "brake", "maintain"],
        "endpoints": [
            "POST /reset",
            "POST /step",
            "GET  /state",
            "GET  /score",
            "GET  /tasks",
        ],
    }


@app.post("/reset")
def reset(request: ResetRequest = ResetRequest()):
    task_name = request.task_name or "medium"
    try:
        env   = ShuttleEnv(task_name=task_name)
        # Custom worker positions won't map cleanly to graph directly unless expanded,
        # but ignoring for graph version since graph positions are node/edge specific.
            
        state = env.state()
        envs[task_name] = env
        return {
            "observation": state,
            "task":        task_name,
            "done":        False,
            "message":     f"Environment reset for task '{task_name}'",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(request: StepRequest):
    task_name = request.task_name or "medium"
    if task_name not in envs:
        env = ShuttleEnv(task_name=task_name)
        env.reset()
        envs[task_name] = env

    env = envs[task_name]
    actions = request.actions_dict if request.actions_dict else request.action
    state, rewards, done, info = env.step(actions)
    return {
        "observation": state,
        "rewards":     rewards,
        "done":        done,
        "info":        info,
    }


@app.get("/state")
def get_state(task_name: str = "easy"):
    if task_name not in envs:
        raise HTTPException(
            status_code=400,
            detail=f"Call POST /reset first for task '{task_name}'."
        )
    return {"observation": envs[task_name].state()}


@app.get("/score")
def score(task_name: str = "easy"):
    if task_name not in envs:
        raise HTTPException(
            status_code=400,
            detail=f"Call POST /reset first for task '{task_name}'."
        )
    metrics = envs[task_name].get_metrics()
    return compute_scores(metrics)


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "name":        "easy",
                "description": "Straight tunnel, no workers. Maintain 6 m/s target speed.",
                "max_steps":   60,
            },
            {
                "name":        "medium",
                "description": "Straight tunnel with 2 fixed human workers. Slow near workers.",
                "max_steps":   80,
            },
            {
                "name":        "hard",
                "description": "Narrow tunnel, random workers, dust events, uphill grade.",
                "max_steps":   100,
            },
        ]
    }
