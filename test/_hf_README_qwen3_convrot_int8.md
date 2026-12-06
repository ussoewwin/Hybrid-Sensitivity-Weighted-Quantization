---
license: apache-2.0
base_model:
  - huihui-ai/Qwen3-4B-abliterated
  - huihui-ai/Qwen3-8B-abliterated
  - huihui-ai/Huihui-Qwen3-VL-4B-Thinking-abliterated
  - huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated
tags:
  - qwen3
  - text-generation
  - conversational
  - abliterated
  - uncensored
  - safetensors
  - fp16
  - int8
  - convrot
  - hswq
  - single-file
  - vision-language
pipeline_tag: text-generation
library_name: transformers
---

# Qwen3 Abliterated FP16 & ConvRot INT8 Collection

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

This repository provides single-file `.safetensors` releases for **Qwen3 abliterated** variants across **FP16** and **HSWQ ConvRot INT8** (Hybrid-Sensitivity-Weighted-Quantization).

It serves as a unified release collection combining pure text LLM variants (4B, 8B) and multimodal Vision-Language variants (VL-4B-Thinking, VL-4B-Instruct) with safety vectors removed/abliterated.

- **Technical Details & Quantization Framework:** [Hybrid-Sensitivity-Weighted-Quantization (HSWQ)](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)
- **ComfyUI Loader for ConvRot INT8:** [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)

## 🟢 Available Models & Repository Files
| Filename | Architecture | Format / Precision | Size | Upstream Base Model | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen3_4b_abliterated_fp16_converted.safetensors` | Qwen3 4B | Single-file FP16 | ~8.04 GB | `huihui-ai/Qwen3-4B-abliterated` | Available |
| `qwen3_4b_abliterated_hswq_convrot_int8.safetensors` | Qwen3 4B | HSWQ ConvRot INT8 | ~4.37 GB | `huihui-ai/Qwen3-4B-abliterated` | Available |
| `Qwen3-8B-abliterated-fp16.safetensors` | Qwen3 8B | Single-file FP16 | ~16.38 GB | `huihui-ai/Qwen3-8B-abliterated` | Available |
| `Qwen3_VL_4B_Thinking_abliterated.safetensors` | Qwen3 VL 4B Thinking | Single-file FP16 | ~8.88 GB | `huihui-ai/Huihui-Qwen3-VL-4B-Thinking-abliterated` | Available |
| `Qwen3_VL_4B_Thinking_abliterated_hswq_convrot_int8.safetensors` | Qwen3 VL 4B Thinking | HSWQ ConvRot INT8 | ~5.15 GB | `huihui-ai/Huihui-Qwen3-VL-4B-Thinking-abliterated` | Available |
| `Huihui-Qwen3-VL-4B-Instruct-abliterated_hswq_convrot_int8.safetensors` | Qwen3 VL 4B Instruct | HSWQ ConvRot INT8 | ~5.31 GB | `huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated` | Available |

## 💻 Usage

### Hugging Face Transformers (Text Generation)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8"

# Load FP16 single-file safetensors
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]
input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(input_ids, max_new_tokens=512)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### ComfyUI Integration (ConvRot INT8)
For ComfyUI workflows utilizing quantized text encoders or VL models:
1. Install [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools).
2. Place the quantized `.safetensors` model in your ComfyUI models directory (`models/LLM` or `models/text_encoders`).
3. Use the HSWQ Loader node to run ConvRot INT8 tensorwise execution.

## 🔒 Security

**Backdoor audit.** Each file's audit status - verdict strength, weight coverage, the record behind it,
and the limits of what that measurement can show - is in
[Backdoor Audit Verdicts](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/backdoor/Backdoor_Audit_Verdicts.md). The audit code, the procedure and the raw records are in the same
repository.

## 🤝 Credits & Acknowledgments
- **Upstream Qwen3 4B Abliterated:** [huihui-ai/Qwen3-4B-abliterated](https://huggingface.co/huihui-ai/Qwen3-4B-abliterated) (`Apache-2.0`)
- **Upstream Qwen3 8B Abliterated:** [huihui-ai/Qwen3-8B-abliterated](https://huggingface.co/huihui-ai/Qwen3-8B-abliterated) (`Apache-2.0`)
- **Upstream Qwen3 VL 4B Thinking Abliterated:** [huihui-ai/Huihui-Qwen3-VL-4B-Thinking-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3-VL-4B-Thinking-abliterated) (`Apache-2.0`)
- **Upstream Qwen3 VL 4B Instruct Abliterated:** [huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated) (`Apache-2.0`)
- **Original Base Architectures:** Qwen Team (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-4B`, `Apache-2.0`)
- **Quantization Framework:** [Hybrid-Sensitivity-Weighted-Quantization (HSWQ)](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`)

## 📜 License
- **Model Weights:** Released under the **Apache 2.0** license, inherited from the upstream `huihui-ai` releases and Qwen Team base architectures. Please abide by the original licenses and usage guidelines.
- **Quantization Tooling:** HSWQ quantization scripts and repository code are licensed under **AGPL-3.0**.
