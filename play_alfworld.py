"""Play one ALFWorld game through the LoRA service: /plan once, then /next_command after every reply.

Needs the service running (uvicorn llama_api_service_lora:app) and, on this machine, `pip install alfworld`
plus the game data (`alfworld-download`, which puts it in $ALFWORLD_DATA).

Usage:
    python play_alfworld.py --task "salt shaker in the cabinet"
    python play_alfworld.py --task "salt shaker in the cabinet" --no-list   # don't send the accepted commands
"""
import argparse
import glob
import json
import os
import sys

import requests


def find_game(data, split, task):
    """The first game in the split whose first human task description contains `task`."""
    for traj in sorted(glob.glob(os.path.join(data, "json_2.1.1", split, "*", "*", "traj_data.json"))):
        game = os.path.join(os.path.dirname(traj), "game.tw-pddl")
        if not os.path.exists(game):
            continue
        with open(traj, encoding="utf-8") as f:
            desc = json.load(f)["turk_annotations"]["anns"][0]["task_desc"]
        if task.lower() in desc.lower():
            return game, desc
    sys.exit(f"no {split} game whose task contains {task!r}")


def room_description(first_reply):
    """The first reply holds a welcome line, the room and the game's own task text; keep the room."""
    lines = [l.strip() for l in first_reply.split("\n") if l.strip()]
    return next((l for l in lines if l.startswith("You are in the middle of a room")), lines[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="salt shaker in the cabinet")
    ap.add_argument("--split", default="valid_unseen")
    ap.add_argument("--no-list", action="store_true", help="leave out the accepted commands")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--max-commands", type=int, default=50)
    args = ap.parse_args()

    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

    game, task = find_game(os.environ.get("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld")), args.split,
                           args.task)
    infos = textworld.EnvInfos(won=True, admissible_commands=True)
    env = textworld.gym.make(textworld.gym.register_games([game], infos, batch_size=1, asynchronous=False,
                                                          max_episode_steps=args.max_commands,
                                                          wrappers=[AlfredDemangler(), AlfredInfos]))
    obs, info = env.reset()
    room = room_description(obs[0])
    print(f"Task: {task}\n")
    plan = requests.post(f"{args.api}/plan", json={"task": task}).json()["steps"]
    print("Plan (/plan):")
    for i, step in enumerate(plan, 1):
        print(f"  {i}. {step}")
    print()

    history, won = [], False
    for n in range(1, args.max_commands + 1):
        body = {"task": task, "plan": plan, "room": room, "history": history}
        if not args.no_list:
            body["commands"] = [c for c in info["admissible_commands"][0] if c != "help"]
        command = requests.post(f"{args.api}/next_command", json=body).json()["command"]
        obs, _, done, info = env.step([command])
        reply = obs[0].strip()
        history.append({"command": command, "reply": reply})
        print(f"{n:>2} > {command}\n     {reply[:110]}{' ...' if len(reply) > 110 else ''}", flush=True)
        won = bool(info["won"][0])
        if won or done[0]:
            break
    env.close()
    print(f"\n{'Task finished' if won else 'Not finished'} after {len(history)} commands.")


if __name__ == "__main__":
    main()
