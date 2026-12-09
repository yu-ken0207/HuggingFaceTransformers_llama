"""The fine-tuned task-planning agents as a FastAPI service.

One 4-bit Llama 3.1 8B base model with four LoRA adapters from Hugging Face:
- TaskDecomposer: a household task -> a list of high-level steps (POST /plan);
- SubTaskPlanner: one step -> one ALFWorld command, without seeing the environment (POST /step_command);
- InteractivePlanner: picks the next command from the commands the environment accepts now;
- InteractivePlanner-NoList: writes the next command itself, for environments that don't list them.
POST /next_command uses InteractivePlanner when the request has `commands`, and the no-list one when it doesn't.

The prompts match the training template in llama-lora-finetuner character for character (8-space
indentation, the prompt ends with 7 spaces), with greedy decoding, as in its evaluation.

Run:
    uvicorn llama_api_service_lora:app --host 127.0.0.1 --port 8000
"""
import ast
import re
import threading

import torch
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ADAPTERS = {
    "decomposer": "yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA",
    "subtask": "yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA",
    "planner": "yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA",
    "planner_nolist": "yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA",
}
INSTRUCTIONS = {
    "decomposer": "以下是一個總體任務描述和其對應的高階步驟。請學習總體任務與高階步驟的關係，並根據高階步驟生成總體任務描述。",
    "subtask": "你是一個室內導航助手。請根據子任務描述（subTask_descs），決定下一步需要執行的動作（action）",
    "planner": "你是居家機器人的執行助手。請根據任務、計畫、房間、最近的指令和遊戲回應，從可用的指令中選出下一條要執行的指令（action）",
    "planner_nolist": "你是居家機器人的執行助手。請根據任務、計畫、房間、最近的指令和遊戲回應，寫出下一條要執行的指令（action）",
}
HISTORY = 6  # recent (command, reply) pairs the planners were trained with
IND = " " * 8

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="cuda", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, ADAPTERS["decomposer"], adapter_name="decomposer")
for name in ("subtask", "planner", "planner_nolist"):
    model.load_adapter(ADAPTERS[name], adapter_name=name)
model.eval()
lock = threading.Lock()  # one request at a time: the active adapter is shared state

app = FastAPI(title="Llama task planner (LoRA)")


def prompt(adapter, input_text):
    """The training template of llama-lora-finetuner/main.py, ending with 7 spaces."""
    return ("Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n"
            f"{IND}\n{IND}### Instruction:\n{IND}{INSTRUCTIONS[adapter]}\n{IND}\n{IND}### Input:\n{IND}{input_text}\n"
            f"{IND}\n{IND}### Response:\n{IND[:-1]}")


def generate(adapter, input_text, max_new_tokens):
    with lock, torch.no_grad():
        model.set_adapter(adapter)
        enc = tokenizer(prompt(adapter, input_text), return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def format_input(task, plan, room, history, commands):
    """The planner input, as built by format_input in llama-lora-finetuner/interactive/build_data.py."""
    lines = [f"Task: {task}", "Plan:"] + [f"{i}. {s}" for i, s in enumerate(plan or ["(none)"], 1)]
    lines += [f"Room: {room}", "Recent:"]
    lines += [f"> {h.command}\n{h.reply}" for h in history[-HISTORY:]] or ["(none)"]
    if commands is not None:
        lines += ["Commands you can use: " + ", ".join(commands)]
    return "\n".join(lines)


def first_command(text):
    """The first non-empty line, cleaned as in llama-lora-finetuner's evaluation."""
    first = next((l.strip() for l in text.splitlines() if l.strip()), "")
    return re.sub(r"^(class|command)\s*:\s*", "", first, flags=re.I).strip("`'\"").rstrip(".").strip()


def parse_steps(text):
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            v = ast.literal_eval(m.group(0))
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                return [x.strip() for x in v if x.strip()]
        except (ValueError, SyntaxError):
            pass
    return [line.strip() for line in text.splitlines() if line.strip()]


class PlanRequest(BaseModel):
    task: str = Field(examples=["Place the salt shaker in the cabinet beside the fridge."])


class PlanResponse(BaseModel):
    steps: list[str]


@app.post("/plan", response_model=PlanResponse)
def plan(request: PlanRequest):
    """Break a household task into high-level steps (TaskDecomposer)."""
    return PlanResponse(steps=parse_steps(generate("decomposer", request.task, 384)))


class StepCommandRequest(BaseModel):
    step: str = Field(examples=["Pick up the salt shaker from the counter."])


class StepCommandResponse(BaseModel):
    command: str


@app.post("/step_command", response_model=StepCommandResponse)
def step_command(request: StepCommandRequest):
    """One step description -> one ALFWorld command (SubTaskPlanner). It doesn't see the environment, so object
    and receptacle numbers are guesses; use /next_command to act in an environment."""
    return StepCommandResponse(command=first_command(generate("subtask", request.step, 32)))


class Step(BaseModel):
    command: str
    reply: str


class NextCommandRequest(BaseModel):
    task: str
    plan: list[str] = Field(default=[], description="steps from /plan; empty means no plan")
    room: str = Field(description="the room description from the start of the episode")
    history: list[Step] = Field(default=[], description="commands sent so far with the environment's replies; "
                                                         "only the last 6 are used")
    commands: list[str] | None = Field(default=None, description="the commands the environment accepts now; "
                                                                 "leave out if it doesn't list them")

    model_config = {"json_schema_extra": {"examples": [{
        "task": "Place the salt shaker in the cabinet beside the fridge.",
        "plan": ["Turn around and walk to the counter to the right of the fridge.",
                 "Pick up the salt shaker from the counter.",
                 "Turn around and walk to the fridge.",
                 "Open the cabinet beside the fridge and place the salt shaker inside."],
        "room": ("You are in the middle of a room. Looking quickly around you, you see a cabinet 6, a cabinet 5, "
                 "a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 3, "
                 "a countertop 2, a countertop 1, a drawer 3, a drawer 2, a drawer 1, a fridge 1, a garbagecan 1, "
                 "a microwave 1, a shelf 3, a shelf 2, a shelf 1, a sinkbasin 1, a stoveburner 4, a stoveburner 3, "
                 "a stoveburner 2, a stoveburner 1, and a toaster 1."),
        "history": [{"command": "go to toaster 1",
                     "reply": "You arrive at toaster 1. On the toaster 1, you see nothing."},
                    {"command": "go to stoveburner 1",
                     "reply": "You arrive at stoveburner 1. On the stoveburner 1, you see a pot 1."}],
    }]}}


class NextCommandResponse(BaseModel):
    command: str
    adapter: str
    in_commands: bool | None = Field(description="whether the command is one of `commands` (null when none were given)")


@app.post("/next_command", response_model=NextCommandResponse)
def next_command(request: NextCommandRequest):
    """The next command, after reading the environment (InteractivePlanner or its no-list version)."""
    adapter = "planner" if request.commands is not None else "planner_nolist"
    text = generate(adapter, format_input(request.task, request.plan, request.room, request.history,
                                          request.commands), 32)
    command = first_command(text).lower()
    in_commands = command in request.commands if request.commands is not None else None
    return NextCommandResponse(command=command, adapter=ADAPTERS[adapter], in_commands=in_commands)


@app.get("/health")
def health():
    return {"base_model": BASE_MODEL, "adapters": ADAPTERS}
