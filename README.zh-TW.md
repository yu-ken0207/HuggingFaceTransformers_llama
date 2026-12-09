# Llama Task Planner API

[English](README.md) | **繁體中文**

[![Checks](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml)

用 Llama 3.1 8B Instruct 做居家機器人任務規劃的 FastAPI 服務。主要的服務載入四個用 [llama-lora-finetuner](https://github.com/yu-ken0207/llama-lora-finetuner) 訓練的 LoRA 權重：把任務拆成步驟，並在環境每回應一次後給下一條指令。同樣這些 Agent 在 ALFWorld 訓練沒看過的房間做完約七成任務。另一個服務直接用底模，提供一般對話生成和工具呼叫。

![終端機執行 play_alfworld.py 連到 LoRA 服務。任務：把鹽罐放進冰箱旁的櫃子。/plan 回傳四個步驟；接著 /next_command 依序看了烤麵包機、四個爐子、水槽和兩個架子，在 shelf 2 找到鹽罐，拿起來放進 cabinet 1。11 條指令做完任務。](docs/play-alfworld.gif)

這是 [`play_alfworld.py`](play_alfworld.py) 真的跑一次的畫面，照實際速度錄製，用一張 NVIDIA Blackwell 顯示卡（[製作方法](docs/make_demo_gif.py)）。計畫說鹽罐在流理台上，實際上不在，所以 Agent 一路找，直到找到為止。

**Built with Llama**：放在 Hugging Face 的 LoRA 權重由 Meta Llama 3.1 微調而來，授權見最下方。

| 服務 | 啟動方式 | 功能 |
|---|---|---|
| 微調過的 Agent | `docker compose up --build` 或 `uvicorn llama_api_service_lora:app` | `/plan`、`/step_command`、`/next_command`，用四個 LoRA 權重 |
| 底模加工具 | `uvicorn llama_api_service_function:app` | `/generate` 和 `/generate_with_function`（每次請求自訂工具） |

## 微調過的 Agent

[`llama_api_service_lora.py`](llama_api_service_lora.py) 只載入一次 4-bit 底模，四個權重疊在上面。每個請求切換到需要的權重，一次處理一個請求。

| 端點 | 權重 | 輸入 → 輸出 | ALFWorld `valid_unseen`，LoRA（有提示的底模） |
|---|---|---|---|
| `/plan` | [TaskDecomposer](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) | 一件任務 → 高階步驟 | ROUGE-L F1 **0.528**（0.421） |
| `/step_command` | [SubTaskPlanner](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) | 一個步驟 → 一條指令，看不到環境 | 指令吻合（不比物件編號）**65.3%**（57.0%） |
| `/next_command`，有給 `commands` | [InteractivePlanner](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA) | 目前的狀態和可用指令 → 下一條指令 | 做完的任務 **72.4%**（11.2%） |
| `/next_command`，沒給 `commands` | [InteractivePlanner-NoList](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA) | 目前的狀態 → 模型自己寫的下一條指令 | 做完的任務 **69.4%** |

提示詞跟訓練時一字不差，也跟評估一樣用貪婪解碼。數字怎麼量的、有哪些限制：[逐步分數](https://github.com/yu-ken0207/llama-lora-finetuner/blob/main/README.zh-TW.md#前三個-agent-的逐步分數)、[每一步都看遊戲回應的規劃器](https://github.com/yu-ken0207/llama-lora-finetuner/blob/main/README.zh-TW.md#每一步都看遊戲回應的規劃器)。

要在環境裡做事，每個任務先呼叫一次 `/plan`，之後環境每回應一次就呼叫一次 `/next_command`。`/step_command` 看不到環境，物件和容器的編號都是猜的：前幾個 Agent 串起來、不看遊戲回應時，同樣這些任務最多只做完 9.7%。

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

這場的鹽罐其實在 `shelf 2`，這個權重不可能知道。

### `/next_command`

要送：

- `task`、`plan`（`/plan` 回的步驟，也可以給空清單）；
- `room`：一開始的房間描述；
- `history`：到目前送過的指令和環境的回應（只用最後 6 筆）；
- `commands`（可不給）：環境現在接受的指令。有給就由 InteractivePlanner 從裡面挑一條；沒給就由不給清單的權重自己寫。

回傳 `command`、寫出這條指令的 `adapter`，以及 `in_commands`（指令在不在 `commands` 裡；沒給 `commands` 時是 `null`）。

動圖那場的第 3 條指令，已經看過烤麵包機和一個爐子：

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

### 玩完整的一場

[`play_alfworld.py`](play_alfworld.py) 透過服務玩一場 ALFWorld，就是動圖裡那樣。要先 `pip install alfworld`，再下載遊戲資料（`alfworld-download`，放在 `$ALFWORLD_DATA`）：

```bash
python play_alfworld.py --task "salt shaker in the cabinet"             # 送出可用指令
python play_alfworld.py --task "salt shaker in the cabinet" --no-list   # 讓模型自己寫指令
```

### 實測

2026 年 12 月在 Linux ARM64、NVIDIA Blackwell 顯示卡、CUDA 13.0 上，跟 [llama-lora-finetuner 的評估紀錄](https://github.com/yu-ken0207/llama-lora-finetuner/tree/main/eval/results)比對：

- `/next_command`：給 12 場遊戲紀錄裡的歷史，485 步有 484 步回傳的指令跟紀錄一樣；
- `/step_command`：200 步有 197 步跟紀錄一樣；
- `/plan`：60 個任務有 45 個跟紀錄一樣。

差異都來自評估時批次生成：改用評估程式一次跑一筆，每一個都跟服務的輸出一樣。

### 限制

- 這些模型只懂 ALFWorld 文字遊戲：它的房間、物件名稱和指令格式。換到別的環境，要用同樣的說法描述。
- 服務沒有身分驗證，只能在自己的電腦或信任的網路上跑，不要直接開在網際網路上。

## 底模加工具

[`llama_api_service_function.py`](llama_api_service_function.py) 直接提供 Llama 3.1 8B Instruct。先把檔案裡的 `model_id` 改成模型所在的路徑。

### `/generate`

根據使用者的訊息產生回覆。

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

每次請求都能用 JSON schema 自訂工具；有呼叫工具時，回應的 `tool_call` 會標出來。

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

### 記憶體

預設用 float32 載入。顯示卡記憶體不夠時：

- 用 `dtype=torch.float16`，記憶體比 float32 少一半；
- 把 `quantization_config=transformers.BitsAndBytesConfig(load_in_8bit=True)` 那行取消註解，權重量化成 8-bit；
- 調低 `max_new_tokens`，或換小一點的模型。

這個服務在上面同一台機器、以 Llama 3.2 1B Instruct 代替 8B 實測過，float32 和 8-bit 都跑過。`text_generation.py` 和 `call_testgenerate_api.py` 是底模和呼叫 `/generate` 的小範例。

## 安裝

### 用 Docker

需要支援 CUDA 13.0 的 NVIDIA 驅動（580 以上）和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。下面的指令會建好 LoRA 服務，開在 `127.0.0.1:8000`：

```bash
git clone https://github.com/yu-ken0207/llama-task-planner-api.git
cd llama-task-planner-api
docker compose up --build -d
curl -s http://127.0.0.1:8000/health
```

第一次啟動時會下載權重，存在 `hf-cache` 這個 volume 裡。用 `docker compose down` 停止。映像檔在 ARM64 約 6 GB、x86_64 約 10 GB。

2026 年 12 月兩種都實測過：Linux ARM64 加 NVIDIA GB10（驅動 580.159），以及 Linux x86_64 加 NVIDIA RTX PRO 6000 Blackwell（驅動 580.196）。兩台上，上面三個 README 範例的輸出都跟寫的一樣；`play_alfworld.py` 有給和沒給可用指令，都在 11 條指令內做完鹽罐那場。

想用同樣方法檢查自己裝好的服務，在服務開著時執行 `python check_readme_examples.py`。它會送出 README 的每個範例，並列出輸出是否一樣。

### 用 pip

- Python 3.11 以上（實測 3.12），以及支援 CUDA 的顯示卡。
- 先依顯示卡的 CUDA 版本裝 torch（其他版本的指令在 [PyTorch 官網](https://pytorch.org/get-started/locally/)），再裝其他套件。`environment.yml` 只負責建立 Python 環境。

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
pip install -r requirements.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 減少記憶體碎片
uvicorn llama_api_service_lora:app --host 127.0.0.1 --port 8000
```

第一次啟動時會從 Hugging Face 下載權重。`requirements.txt` 是 2026 年 11～12 月實測過的版本，Docker 映像檔也是用同樣的指令裝同樣的版本。其他 CUDA 版本換成對應的 torch 安裝指令即可。GitHub 自動檢查也會確認套件版本在 Python 3.11 和 3.12 都裝得起來。

## License

- 程式碼：Apache-2.0，見 [LICENSE](LICENSE)。
- 放在 Hugging Face 的 LoRA 權重：由 Meta Llama 3.1 衍生，依 [Llama 3.1 Community License](LICENSE-LLAMA-3.1) 散布，使用時須遵守 [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md)；另見 [NOTICE](NOTICE)。

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
