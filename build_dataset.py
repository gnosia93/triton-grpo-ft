import glob
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

# 1. 프롬프트 템플릿 정의 (모델의 출력 규격 강제 + 입력 크기 힌트 포함)
SYSTEM_PROMPT_TEMPLATE = """당신은 GPU 커널 최적화 전문가입니다. 
주어진 PyTorch `Model`과 동일한 수학적 연산을 수행하면서, 메모리 접근과 실행 속도가 최적화된 OpenAI Triton 커널을 작성하세요.

[규칙]
1. 추론 과정은 반드시 `<think>...</think>` 태그 안에 작성하세요.
2. 최종 코드는 단일 ```python ... ``` 블록 안에 작성하세요.
3. 커널을 호출하는 최상위 래퍼 함수 이름은 반드시 `triton_forward`여야 하며, 원본 `Model.forward`와 동일한 인자를 받아야 합니다.
4. PyTorch의 고수준 연산(예: torch.matmul, F.softmax 등)을 그대로 호출하는 꼼수를 쓰지 말고, `@triton.jit` 데코레이터가 붙은 커스텀 커널을 구현하세요.

[입력 텐서 사양 힌트]
{input_spec}

[변환할 PyTorch 코드]
```python
{pytorch_code}
```"""

# 2. 합성 데이터 생성을 위한 연산 템플릿 정의
KERNEL_TEMPLATES = [
    {
        "name": "vector_add",
        "difficulty": "level1",
        "input_spec_template": "- x, y: 1D 텐서, 크기=({shape_1},) 또는 ({shape_2},), dtype={dtype}, device='cuda'",
        "code_template": """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, y):
        return x + y

def get_inputs():
    shapes = [{shape_1}, {shape_2}]
    s = shapes[torch.randint(0, len(shapes), (1,)).item()]
    return [
        torch.randn(s, device='cuda', dtype={dtype}),
        torch.randn(s, device='cuda', dtype={dtype})
    ]
""",
    },
    {
        "name": "fused_bias_gelu",
        "difficulty": "level2",
        "input_spec_template": "- x: ({dim_b}, {dim_n}), bias: ({dim_n},), dtype={dtype}, device='cuda'",
        "code_template": """import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, bias):
        return F.gelu(x + bias)

def get_inputs():
    B, N = {dim_b}, {dim_n}
    return [
        torch.randn(B, N, device='cuda', dtype={dtype}),
        torch.randn(N, device='cuda', dtype={dtype})
    ]
""",
    },
    {
        "name": "row_softmax",
        "difficulty": "level1",
        "input_spec_template": "- x: ({dim_b}, {dim_n}), 마지막 차원(dim=-1) 기준 Softmax, dtype={dtype}, device='cuda'",
        "code_template": """import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return F.softmax(x, dim=-1)

def get_inputs():
    B, N = {dim_b}, {dim_n}
    return [
        torch.randn(B, N, device='cuda', dtype={dtype})
    ]
""",
    },
    {
        "name": "rmsnorm_residual",
        "difficulty": "level2",
        "input_spec_template": "- x, residual: ({dim_b}, {dim_n}), weight: ({dim_n},), dtype={dtype}, device='cuda'",
        "code_template": """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-6
    def forward(self, x, residual, weight):
        hidden = x + residual
        variance = hidden.pow(2).mean(-1, keepdim=True)
        hidden = hidden * torch.rsqrt(variance + self.eps)
        return hidden * weight

def get_inputs():
    B, N = {dim_b}, {dim_n}
    return [
        torch.randn(B, N, device='cuda', dtype={dtype}),
        torch.randn(B, N, device='cuda', dtype={dtype}),
        torch.ones(N, device='cuda', dtype={dtype})
    ]
""",
    },
]


def extract_model_only(full_code: str) -> str:
    """reference_code에서 채점용 get_inputs()를 제외하고 순수 Model 코드만 추출"""
    lines = full_code.split("\n")
    model_lines = []
    for line in lines:
        if line.startswith("def get_inputs"):
            break
        model_lines.append(line)
    return "\n".join(model_lines).strip()


def generate_synthetic_dataset(num_samples: int = 100) -> List[Dict[str, Any]]:
    """다양한 Shape(2의 거듭제곱 + 비정형 홀수 크기)와 Dtype으로 합성 데이터 생성"""
    dataset = []
    dims_b = [32, 128, 512, 1024, 2048, 333, 1023]
    dims_n = [128, 512, 1024, 4096, 768, 1536, 513, 2049]
    dtypes = ["torch.float16", "torch.bfloat16"]

    for idx in range(num_samples):
        tmpl = random.choice(KERNEL_TEMPLATES)
        dim_b = random.choice(dims_b)
        dim_n = random.choice(dims_n)
        dtype = random.choice(dtypes)

        format_kwargs = {
            "shape_1": dim_b * dim_n,
            "shape_2": (dim_b * dim_n) + 17,
            "dim_b": dim_b,
            "dim_n": dim_n,
            "dtype": dtype,
        }

        full_ref_code = tmpl["code_template"].format(**format_kwargs)
        input_spec = tmpl["input_spec_template"].format(**format_kwargs)
        prompt_code = extract_model_only(full_ref_code)

        dataset.append({
            "problem_id": f"synth_{tmpl['difficulty']}_{tmpl['name']}_{idx:04d}",
            "difficulty": tmpl["difficulty"],
            "prompt": SYSTEM_PROMPT_TEMPLATE.format(
                input_spec=input_spec, pytorch_code=prompt_code
            ),
            "reference_code": full_ref_code,
            "entry_point": "triton_forward",
        })

    return dataset


def convert_kernelbench_dir(kb_dir: str) -> List[Dict[str, Any]]:
    """공식 KernelBench 레포지토리의 .py 파일들을 GRPO용 JSONL 포맷으로 변환"""
    dataset = []
    py_files = sorted(glob.glob(os.path.join(kb_dir, "**", "*.py"), recursive=True))

    for file_path in py_files:
        with open(file_path, "r", encoding="utf-8") as f:
            full_ref_code = f.read()

        if "class Model" not in full_ref_code or "def get_inputs" not in full_ref_code:
            continue

        prompt_code = extract_model_only(full_ref_code)
        rel_name = Path(file_path).stem
        parent_dir = Path(file_path).parent.name

        dataset.append({
            "problem_id": f"kb_{parent_dir}_{rel_name}",
            "difficulty": parent_dir,
            "prompt": SYSTEM_PROMPT_TEMPLATE.format(
                input_spec="- 동적 크기 지원 (get_inputs 기준 CUDA 텐서)",
                pytorch_code=prompt_code,
            ),
            "reference_code": full_ref_code,
            "entry_point": "triton_forward",
        })

    return dataset


def save_jsonl(data: List[Dict[str, Any]], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[완료] 총 {len(data)}개의 데이터가 '{output_path}'에 저장되었습니다.")


if __name__ == "__main__":
    # 1. 합성 데이터 생성
    synth_data = generate_synthetic_dataset(num_samples=100)

    # 2. (선택) 공식 KernelBench 레포를 클론했다면 경로를 지정해 병합
    kb_path = "./KernelBench/KernelBench"
    kb_data = convert_kernelbench_dir(kb_path) if os.path.exists(kb_path) else []

    all_data = synth_data + kb_data
    random.shuffle(all_data)

    # 학습/검증 데이터 분리 (90:10)
    split_idx = int(len(all_data) * 0.9)
    save_jsonl(all_data[:split_idx], "data/train.jsonl")
    save_jsonl(all_data[split_idx:], "data/eval.jsonl")
```

---

### 실행 방법
터미널에서 아래 명령어를 실행하면 `data/train.jsonl`(90개)과 `data/eval.jsonl`(10개) 파일이 즉시 생성됩니다.

```bash
python build_dataset.py
```

<FollowUp>
이제 데이터셋 스크립트가 준비되었으니, 다음 단계로 어떤 코드를 작성해 드릴까요?
* **AI가 짠 Triton 코드를 실제로 GPU에서 실행해 점수를 매기는 `reward.py` 코드**
* **이 데이터셋과 `reward.py`를 연결해 실제 GRPO 학습을 돌리는 `train.py` 코드**
</FollowUp>
