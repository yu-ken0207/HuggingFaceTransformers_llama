# Llama API 服務（FastAPI）

[English](README.md) | **繁體中文**

[![Checks](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml/badge.svg)](https://github.com/yu-ken0207/llama-task-planner-api/actions/workflows/check.yml)

**Built with Llama**：放在 Hugging Face 的 LoRA 權重由 Meta Llama 3.1 微調而來，授權見最下方。

把 Meta Llama 3.1 8B Instruct 包成 FastAPI 服務，用來做機器人任務規劃：`/generate` 是一般的對話生成，`/generate_with_function` 讓呼叫端用 JSON schema 定義工具（例如把「把書放到邊桌上」拆成步驟）。另一個服務載入兩個 LoRA 權重，分別做任務拆解和子任務規劃，權重放在 Hugging Face，是用 [llama-lora-finetuner](https://github.com/yu-ken0207/llama-lora-finetuner) 訓練的。第三個服務會看環境的回應：每回應一次就給下一條指令（`/plan`、`/next_command`），用的是在 ALFWorld 沒看過的房間做完約七成任務的 Agent。

| 權重 | Hugging Face | ALFWorld `valid_unseen`：底模用訓練提示詞／有提示的底模／LoRA |
|---|---|---|
| 任務拆解 | [Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-TaskDecomposer-LoRA) | ROUGE-L F1 0.207／0.421／**0.528** |
| 子任務規劃 | [Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-SubTaskPlanner-LoRA) | 指令吻合（不比物件編號）0.0%／57.0%／**65.3%** |

| 互動式服務的權重 | Hugging Face | ALFWorld `valid_unseen` 做完的任務：有提示的底模／LoRA |
|---|---|---|
| 下一條指令，從可用指令挑 | [Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-LoRA) | 11.2%／**72.4%** |
| 下一條指令，沒有清單自己寫 | [Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA](https://huggingface.co/yu-ken0207/Llama-3.1-8B-ALFWorld-InteractivePlanner-NoList-LoRA) | **69.4%**（底模沒跑過不給清單的版本） |

「有提示的底模」是同一個底模，但寫明答案格式、附上範例。怎麼量的、有哪些限制，見 [llama-lora-finetuner 的結果](https://github.com/yu-ken0207/llama-lora-finetuner/blob/main/README.zh-TW.md#前三個-agent-的逐步分數)（互動式的見[每一步都看遊戲回應的規劃器](https://github.com/yu-ken0207/llama-lora-finetuner/blob/main/README.zh-TW.md#每一步都看遊戲回應的規劃器)）。


- 一般的文字生成（`/generate`）
- 每次請求自訂工具的生成（`/generate_with_function`）

## 功能特點

### 文字生成
- 用 `/generate` 根據訊息產生回覆。

### 每次請求自訂工具
- 用 JSON schema 定義工具，處理像拆解任務這類工作（`/generate_with_function`）。

### 看環境回應
- `/plan` 把任務拆成步驟，`/next_command` 看過環境的回應後給下一條指令（`llama_api_service_interactive.py`）。

### 大模型省記憶體
- 支援 `torch.float16` 和 8-bit 量化，減少顯示卡記憶體用量。

## 環境需求
- Python 3.11+（實測 3.12）
- 支援 CUDA 的 GPU
- 先依顯示卡的 CUDA 版本安裝 torch（其他 CUDA 版本的指令見 [PyTorch 官網](https://pytorch.org/get-started/locally/)），再裝其他套件；`environment.yml` 只建立 Python 環境：

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
pip install -r requirements.txt
```

`requirements.txt` 是 2026 年 11 月實測過的版本（transformers 5.17.0、unsloth 2026.10.11 等），在 Linux ARM64、NVIDIA Blackwell 顯示卡、CUDA 13.0 上實測過兩個服務的 `/generate` 與 `/generate_with_function`（原版模型服務以 Llama 3.2 1B Instruct 代替 8B 測試，float32 與 8-bit 量化都跑過）。互動式服務 2026 年 12 月在同一台機器實測：給 12 場 ALFWorld 遊戲紀錄裡的歷史，485 步裡有 484 步回傳的指令跟 [llama-lora-finetuner 評估紀錄](https://github.com/yu-ken0207/llama-lora-finetuner/tree/main/eval/results)一樣；那 1 步和部分 `/plan` 的差異來自評估時批次生成，改用評估程式一次跑一筆就一致。x86 電腦照同樣步驟、把 torch 換成自己 CUDA 版本的安裝指令即可，但沒有實機測過；GitHub 自動檢查會確認套件版本在 x86、Python 3.11 和 3.12 都裝得起來（版本不衝突）。

> **注意**：unsloth 目前只支援 datasets 5.0 以前的版本，跟著裝進來的 datasets 4.8.5 與 fsspec 各有一個已知漏洞，分別出在「資料夾型資料集」與「Kerchunk 參考檔」，這個服務沒有用到。這個服務也沒有驗證機制，只建議在自己的電腦或可信任的內網測試，不要直接開到網際網路上。

## 設定步驟

### 1. 環境設定
為了避免記憶體碎片、讓 GPU 用得更有效率，先設定環境變數：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 2. 啟動 API
啟動 FastAPI 服務：

原版 Llama 3.1（支援工具呼叫）。先把 `llama_api_service_function.py` 裡的 `model_id` 改成模型所在的路徑：

```bash
uvicorn llama_api_service_function:app --host 0.0.0.0 --port 8000
```

或從 Hugging Face 載入兩個 LoRA 權重（任務拆解、子任務規劃，另外需要 `unsloth`；第一次啟動時會自動下載）：

```bash
uvicorn llama_api_service_fintune:app --host 0.0.0.0 --port 8000
```

或互動式服務：TaskDecomposer 和兩個 InteractivePlanner 共用一個底模（需要 `peft`，不需要 `unsloth`；第一次啟動時會自動下載權重）：

```bash
uvicorn llama_api_service_interactive:app --host 127.0.0.1 --port 8000
```

## API 端點說明

### 1. `/generate`
- **說明**：根據使用者的訊息產生回覆。
- **請求範例**：

  ```json
  {
    "messages": [
      {"role": "system", "content": "角色：專業的任務規劃機器人"},
      {"role": "user", "content": "將刀子和杯子移動到櫃檯。"}
    ],
    "max_new_tokens": 256
  }
  ```
- **回應範例**：

  ```json
  {
    "role": "assistant",
    "content": "1. 找到刀子。2. 拿起刀子。3. 找到杯子。4. 拿起杯子。5. 走到櫃檯。6. 將刀子和杯子放在櫃檯上。"
  }
  ```

### 2. `/generate_with_function`
- **說明**：讓呼叫端自訂工具，處理比較複雜的生成任務。
- **請求範例**：

  ```json
  {
    "messages": [
      {"role": "system", "content": "接收一個任務，將其分解成多個步驟。"},
      {"role": "user", "content": "將書本放在側桌上。"}
    ],
    "tools": [
      {
        "name": "decompose_task",
        "description": "將任務分解為子任務，並返回包含子任務列表的 JSON 對象。",
        "parameters": {
          "type": "object",
          "properties": {
            "tasks": {
              "type": "array",
              "items": {
                "type": "object",
                "properties": {
                  "task": {"type": "string", "description": "子任務的名稱。"},
                  "description": {"type": "string", "description": "子任務的描述。"}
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
- **回應範例**：

  ```json
  {
    "role": "assistant",
    "content": "{\"tasks\": [{\"task\": \"找到書本\", \"description\": \"定位書本的位置。\"}, {\"task\": \"拿起書本\", \"description\": \"將書本提起來。\"}, {\"task\": \"走到側桌\", \"description\": \"接近側桌。\"}, {\"task\": \"將書本放在側桌上\", \"description\": \"輕輕地將書本放在側桌上。\"}]}"
  }
  ```

### 3. `/plan` 和 `/next_command`（互動式服務）

給「做一步、看回應、再做下一步」的 Agent 用。每個任務先呼叫一次 `/plan`，之後環境每回應一次就呼叫一次 `/next_command`。

- **`/plan`**：送 `{"task": "..."}`，回傳 `{"steps": [...]}`（TaskDecomposer）。
- **`/next_command`** 要送：
  - `task`、`plan`（`/plan` 回的步驟，也可以給空清單）；
  - `room`：一開始的房間描述；
  - `history`：到目前送過的指令和環境的回應（只用最後 6 筆）；
  - `commands`（可不給）：環境現在接受的指令。有給就由 InteractivePlanner 從裡面挑一條；沒給就由不給清單的權重自己寫。
- 回傳 `command`、寫出這條指令的 `adapter`，以及 `in_commands`（指令在不在 `commands` 裡；沒給 `commands` 時是 `null`）。

範例：一場 ALFWorld 遊戲紀錄的第 3 條指令。Agent 已經看過烤麵包機和一個爐子，還沒找到鹽罐：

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

這些模型只懂 ALFWorld 文字遊戲：它的房間、物件名稱和指令格式。換到別的環境，要用同樣的說法描述。提示詞跟訓練時一字不差，也跟評估一樣用貪婪解碼。

## 省記憶體的設定

### `dtype=torch.float16`
- **作用**：用 16-bit 浮點數（FP16）計算和儲存，記憶體用量是 float32 的一半。
- **好處**：新一點的 GPU（例如 NVIDIA Ampere 架構）都支援，推論也比較快。

### `quantization_config=BitsAndBytesConfig(load_in_8bit=True)`
- **作用**：把模型權重量化成 8-bit，大幅減少記憶體用量。
- **好處**：顯示卡記憶體不夠時，也能跑比較大的模型（例如 13B、30B）。

## 程式邏輯

1. **模型初始化**：
   - 原版模型服務預設用 float32 載入，顯示卡記憶體不夠時可以打開 8-bit 量化（見「顯示卡記憶體不足」）；LoRA 服務用 FP16 加 4-bit 量化載入兩個模型。互動式服務只用 bfloat16 載入一次 4-bit 底模，每個請求切換到需要的權重，一次處理一個請求。

2. **API 端點**：
   - `/generate`：基本的文字生成。
   - `/generate_with_function`：需要用到工具的任務。
   - `/plan`、`/next_command`：任務步驟和下一條指令（互動式服務）。

3. **每次請求自訂工具**：
   - 呼叫端可以用 JSON schema 定義這次要用的工具。

4. **回應解析**：
   - 檢查生成內容裡有沒有工具呼叫，結果放在回應的 `tool_call`。

## 自訂與擴充

### 新增工具
- 照 `ToolSchema` 的格式定義新工具。
- 修改端點的程式來支援更多工具。

### 調整生成參數
- 修改 `temperature`、`top_p` 等參數，調整回答的風格。

### 更換模型
- 改 `model_id` 就能換成其他 Llama 或 Hugging Face 上的模型。

## 常見問題

### 顯示卡記憶體不足
- **看看有沒有其他程式在用 GPU**：
  ```bash
  nvidia-smi
  ```
- **關掉用不到的程式**：
  ```bash
  kill -9 <PID>
  ```
- **減少 `max_new_tokens` 的值**，例如從 256 減少到 128。
- **啟用 8-bit 量化**：把 `llama_api_service_function.py` 裡這一行的註解拿掉：
  ```python
  quantization_config=transformers.BitsAndBytesConfig(load_in_8bit=True),
  ```
- **選擇較小的模型**（如 7B 而非 13B 或 30B）。

## 未來規劃
- 支援更多工具。
- 針對特定領域微調模型。
- 支援多 GPU 和分散式部署。


## License

- 程式碼：Apache-2.0，見 [LICENSE](LICENSE)。
- 放在 Hugging Face 的兩個 LoRA 權重：由 Meta Llama 3.1 衍生，依 [Llama 3.1 Community License](LICENSE-LLAMA-3.1) 散布，使用時要遵守 [Acceptable Use Policy](USE_POLICY-LLAMA-3.1.md)，另見 [NOTICE](NOTICE)。

Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
