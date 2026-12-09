# Llama Task Planner API

**English** | [繁體中文](README.zh-TW.md)

[![Checks](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml)

FastAPI services for household-robot task planning with Llama 3.1 8B Instruct. The main one serves four LoRA adapters trained with [llama-lora-finetuner](https://github.com/yu-ken0207/llama-lora-finetuner): it breaks a task into steps and, after every reply from the environment, returns the next command. The same agents finish about 70% of ALFWorld's tasks in rooms never seen in training. A second service exposes the base model with chat-style generation and tool calling.

![A terminal running play_alfworld.py against the LoRA service. Task: place the salt shaker in the cabinet beside the fridge. /plan returns four steps; /next_command then checks the toaster, four stove burners, the sink and two shelves, finds the salt shaker on shelf 2, takes it and moves it to cabinet 1. Task finished after 11 commands.](docs/play-alfworld.gif)

A real run of [`play_alfworld.py`](play_alfworld.py), recorded with its real timing on one NVIDIA Blackwell GPU ([how](docs/make_demo_gif.py)). The plan says the salt shaker is on the counter; it isn't, so the agent searches until it finds it.

**Built with Llama**: the LoRA adapters on Hugging Face are fine-tuned from Meta Llama 3.1. See the license section at the bottom.

| Service | Start with | What it does |
|---|---|---|
| Fine-tuned agents | `docker compose up --build` or `uvicorn llama_api_service_lora:app` | `/plan`, `/step_command`, `/next_command` with the four LoRA adapters |
| Base model with tools | `uvicorn llama_api_service_function:app` | `/generate` and `/generate_with_function` (tools defined per request) |

## Fine-tuned agents

[`llama_api_service_lora.py`](llama_api_service_lora.py) loads the 4-bit base model once and the four adapters on top of it. Each request switches to the adapter it needs; requests run one at a time.

| Endpoint | Adapter | Input → output | ALFWorld `valid_unseen`, LoRA (prompted base model) |
|---|---|---|---|
| `/plan` | [TaskDecomposer](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) | a task → high-level steps | ROUGE-L F1 **0.528** (0.421) |
| `/step_command` | [SubTaskPlanner](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) | one step → one command, without seeing the environment | command match, ignoring instance numbers, **65.3%** (57.0%) |
| `/next_command` with `commands` | [InteractivePlanner](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA) | the state of the episode and the accepted commands → the next command | tasks finished **72.4%** (11.2%) |
| `/next_command` without `commands` | [InteractivePlanner-NoList](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA) | the state of the episode → the next command, written by the model | tasks finished **69.4%** |

The prompts match training character for character and decoding is greedy, as in the evaluation. How the numbers were measured, and their limits: [scores per step](https://github.com/yu-ken0207/llama-lora-finetuner#scores-per-step-for-the-first-three-agents) and [the planner that reads the game](https://github.com/yu-ken0207/llama-lora-finetuner#a-planner-that-reads-the-game).

To act in an environment, call `/plan` once per task, then `/next_command` after every reply. `/step_command` doesn't see the environment, so its object and receptacle numbers are guesses: chained without reading the game, the first agents finish at most 9.7% of the same tasks.

### `/plan`

```bash
curl -s http://127.0.0.1:8000/plan -H "Content-Type: application/json" \
  -d '{"task": "Place the salt shaker in the cabinet beside the fridge."}'
```

```json
{"steps": ["Turn around and walk to the counter to the right of the fridge.", "Pick up the salt shaker from the counter.", "Turn around and walk to the fridge.", "Open the cabinet beside the fridge and place the salt shaker inside."]}
```

### `/step_command`

```bash
curl -s http://127.0.0.1:8000/step_command -H "Content-Type: application/json" \
  -d '{"step": "Pick up the salt shaker from the counter."}'
```

```json
{"command": "take saltshaker 1 from countertop 1"}
```

In this game the salt shaker is on `shelf 2`, which this adapter can't know.

### `/next_command`

It takes:

- `task`, `plan` (the steps from `/plan`, or an empty list);
- `room`: the room description from the start of the episode;
- `history`: the commands sent so far, each with the environment's reply (only the last 6 are used);
- `commands` (optional): the commands the environment accepts now. With it, InteractivePlanner picks one of them; without it, the no-list adapter writes the command itself.

It returns `command`, the `adapter` that wrote it, and `in_commands` (whether the command is in `commands`; `null` when none were given).

The third command of the game in the animation, after the toaster and one stove burner:

```bash
curl -s http://127.0.0.1:8000/next_command -H "Content-Type: application/json" -d '{
  "task": "Place the salt shaker in the cabinet beside the fridge.",
  "plan": ["Turn around and walk to the counter to the right of the fridge.", "Pick up the salt shaker from the counter.",
           "Turn around and walk to the fridge.", "Open the cabinet beside the fridge and place the salt shaker inside."],
  "room": "You are in the middle of a room. Looking quickly around you, you see a cabinet 6, a cabinet 5, a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 3, a countertop 2, a countertop 1, a drawer 3, a drawer 2, a drawer 1, a fridge 1, a garbagecan 1, a microwave 1, a shelf 3, a shelf 2, a shelf 1, a sinkbasin 1, a stoveburner 4, a stoveburner 3, a stoveburner 2, a stoveburner 1, and a toaster 1.",
  "history": [{"command": "go to toaster 1", "reply": "You arrive at toaster 1. On the toaster 1, you see nothing."},
              {"command": "go to stoveburner 1", "reply": "You arrive at stoveburner 1. On the stoveburner 1, you see a pot 1."}]
}'
```

```json
{"command": "go to stoveburner 2", "adapter": "yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA", "in_commands": null}
```

### Play a whole game

[`play_alfworld.py`](play_alfworld.py) plays one ALFWorld game through the service, as in the animation. It needs `pip install alfworld` and the game data (`alfworld-download`, stored in `$ALFWORLD_DATA`):

```bash
python play_alfworld.py --task "salt shaker in the cabinet"             # send the accepted commands
python play_alfworld.py --task "salt shaker in the cabinet" --no-list   # let the model write them
```

### Tested

On Linux ARM64 with an NVIDIA Blackwell GPU and CUDA 13.0, in December 2026, against [llama-lora-finetuner's evaluation records](https://github.com/yu-ken0207/llama-lora-finetuner/tree/main/eval/results):

- `/next_command`, given the recorded history of 12 games: the recorded command in 484 of 485 steps;
- `/step_command`: the recorded command for 197 of 200 steps;
- `/plan`: the recorded steps for 45 of 60 tasks.

Every difference comes from batched generation in that evaluation: run one at a time, its code gives the same output as the service in all of them.

### Limits

- The models only know ALFWorld's text game: its rooms, object names and command forms. Another environment has to describe itself in the same words.
- The service has no authentication. Run it only on your own computer or a trusted network, never directly on the internet.

## Base model with tools

[`llama_api_service_function.py`](llama_api_service_function.py) serves Llama 3.1 8B Instruct itself. First set `model_id` in the file to the path of the model.

### `/generate`

Generates a reply to the user's messages.

```json
{
  "messages": [
    {"role": "system", "content": "Role: Professional Task Planning Robot"},
    {"role": "user", "content": "Move a knife and cup to a counter."}
  ],
  "max_new_tokens": 256
}
```

```json
{
  "role": "assistant",
  "content": "1. Find the knife. 2. Pick up the knife. 3. Find the cup. 4. Pick up the cup. 5. Walk to the counter. 6. Place the knife and cup on the counter."
}
```

### `/generate_with_function`

Lets the caller define tools with a JSON schema for each request. The response reports a tool call in `tool_call`.

```json
{
  "messages": [
    {"role": "system", "content": "You will receive a task. Decompose it into multiple steps."},
    {"role": "user", "content": "Put the book on the side table."}
  ],
  "tools": [
    {
      "name": "decompose_task",
      "description": "Decompose the task into subtasks and return a JSON object containing the list of subtasks.",
      "parameters": {
        "type": "object",
        "properties": {
          "tasks": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "task": {"type": "string", "description": "The name of the subtask."},
                "description": {"type": "string", "description": "What the subtask does."}
              },
              "required": ["task", "description"]
            }
          }
        },
        "required": ["tasks"]
      }
    }
  ],
  "max_new_tokens": 256
}
```

```json
{
  "role": "assistant",
  "content": "{\"tasks\": [{\"task\": \"Find the book\", \"description\": \"Locate the book.\"}, {\"task\": \"Pick up the book\", \"description\": \"Lift the book.\"}, {\"task\": \"Walk to the side table\", \"description\": \"Approach the side table.\"}, {\"task\": \"Put the book on the side table\", \"description\": \"Gently place the book on the side table.\"}]}"
}
```

### Memory

It loads in float32 by default. If GPU memory is short:

- `dtype=torch.float16` halves memory compared with float32;
- uncomment `quantization_config=transformers.BitsAndBytesConfig(load_in_8bit=True)` to quantize the weights to 8 bits;
- lower `max_new_tokens`, or use a smaller model.

It was tested with Llama 3.2 1B Instruct instead of 8B, in both float32 and 8-bit, on the same machine as above. `text_generation.py` and `call_testgenerate_api.py` are small examples for the base model and for calling `/generate`.

## Install

### With Docker

Needs an NVIDIA driver for CUDA 13.0 (580 or later) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). This builds the LoRA service and starts it on `127.0.0.1:8000`:

```bash
git clone https://github.com/yu-ken0207/llama-task-planner-api.git
cd llama-task-planner-api
docker compose up --build -d
curl -s http://127.0.0.1:8000/health
```

The adapters are downloaded on first start and kept in the `hf-cache` volume. Stop it with `docker compose down`. The image is about 6 GB on ARM64 and 10 GB on x86_64.

Tested in December 2026 on both: Linux ARM64 with an NVIDIA GB10 (driver 580.159) and Linux x86_64 with an NVIDIA RTX PRO 6000 Blackwell (driver 580.196). On each, all three README examples above returned the output shown, and `play_alfworld.py` finished the salt shaker game in 11 commands with and without the command list.

To check your own setup the same way, run `python check_readme_examples.py` while the service is up. It sends each README example and prints whether the output matches.

### With pip

- Python 3.11+ (tested with 3.12) and a CUDA-capable GPU.
- Install torch for your GPU's CUDA version first (commands for other versions are on the [PyTorch website](https://pytorch.org/get-started/locally/)), then the other packages. `environment.yml` only creates the Python environment.

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
pip install -r requirements.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation
uvicorn llama_api_service_lora:app --host 127.0.0.1 --port 8000
```

The adapters are downloaded from Hugging Face on first start. `requirements.txt` lists the versions tested in November and December 2026; the Docker image installs the same versions with the same commands. For another CUDA version, use the matching torch install command. GitHub Actions also checks that the dependency versions resolve with Python 3.11 and 3.12.

## License

- Code: Apache-2.0, see [LICENSE](LICENSE).
- The LoRA adapters on Hugging Face: derived from Meta Llama 3.1 and distributed under the [Llama 3.1 Community License](LICENSE-LLAMA-3.1). Use must follow the [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md); see also [NOTICE](NOTICE).

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
