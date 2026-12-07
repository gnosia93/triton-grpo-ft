# Triton GPU 커널 생성 AI 강화학습 (GRPO on EKS) 완전 마스터 가이드

## 1. 프로젝트 개요
> **AI(LLM)에게 파이썬 기반 고성능 GPU 커널(`@triton.jit`)을 작성하게 한 뒤, Amazon EKS 상의 격리된 GPU 샌드박스 파드에서 직접 실행·벤치마킹하여 더 빠르고 정확한 코드를 짜도록 강화학습(GRPO)시키는 엔드투엔드 파이프라인**

---

## 2. 핵심 원리 요약

### ① 트리톤 커널 (`@triton.jit`)
* **개념:** OpenAI가 만든 파이썬 기반 GPU 프로그래밍 언어로, C++(CUDA) 없이 파이썬 문법만으로 초고속 GPU 연산 커널을 작성할 수 있습니다.
* **핵심 이점 (Kernel Fusion):** GPU 메모리(VRAM)를 여러 번 왕복하지 않고 한 번만 읽어와 SRAM 캐시에서 연산을 끝내므로 PyTorch 기본 연산 대비 큰 속도 향상을 얻을 수 있습니다.
* **실행 문법 (`add_kernel[grid](...)`):** 파이썬 인덱싱(`__getitem__`) 문법을 활용해 `[grid]`로 병렬 GPU 블록 수를 지정하고 `(args)`로 텐서를 전달하여 JIT 컴파일 및 실행합니다.

### ② GRPO (Group Relative Policy Optimization)
* **별도 평가 모델(Critic) 제거:** 같은 문제에 대해 `vLLM`이 여러 개의 답안(`num_generations=8`)을 생성한 뒤, **그룹 내 평균 점수 대비 상대적 우위(`점수 - 평균`)**를 계산해 학습합니다.
* **확률 업데이트 (`LoRA`):** 평균보다 잘 짠 코드(`+`)에 등장한 토큰의 생성 확률은 높이고, 못 짠 코드(`-`)의 토큰 확률은 낮추도록 LoRA 어댑터를 업데이트합니다.
* **Strictly On-Policy:** 업데이트된 가중치를 다음 생성 직전 `vLLM`에 즉시 동기화하여 항상 최신 정책이 생성한 데이터로만 학습합니다.

---

## 3. 시스템 아키텍처 및 데이터 흐름

```text
[EKS Trainer Pod (GPU)]
 ├── 1. vLLM (Colocated) ──▶ 문제당 8개 코드 생성 (총 16개/스텝)
 ├── 2. SandboxClient ─────▶ 라우팅 스냅샷 고정 후 샌드박스 파드로 병렬 HTTP 요청
 │                              │
 │                              ▼
 │                    [EKS Sandbox Pods (GPU + Time-Slicing + gVisor)]
 │                     ├── 자식 프로세스(subprocess)로 격리 실행 (크래시/타임아웃 방어)
 │                     └── 컴파일 + 정답 검증 + 실행 시간(ms) 측정 후 반환
 │                              │
 └── 3. GRPOTrainer ◀───────────┘
      ├── vLLM Sleep 모드 전환 (역전파용 VRAM 확보)
      └── 상대 점수(Advantage) 계산 및 LoRA 업데이트 후 vLLM 동기화
```

---

## 4. 실행 명령어 및 환경변수 가이드

### ① 실행 명령어 (`rl/trl/train_grpo.py`)

#### 1) 로컬 CPU 배관 점검 (`--dry-run`)
비싼 GPU나 vLLM 없이 로컬 루프백(CPU 샌드박스) 환경에서 전체 통신과 학습 루프가 에러 없이 도는지 2스텝만 검증합니다.
```bash
python rl/trl/train_grpo.py   --dry-run   --model HuggingFaceTB/SmolLM2-135M-Instruct   --output-dir /tmp/grpo-dryrun
```

#### 2) 실전 단일 GPU 학습 실행
```bash
python rl/trl/train_grpo.py   --model Qwen/Qwen2.5-Coder-1.5B-Instruct   --output-dir /outputs/grpo   --max-steps 60   --max-level 2   --num-generations 8   --per-device-batch 4   --grad-accum 4
```

#### 3) 다중 GPU 분산 학습 실행 (`accelerate` + DeepSpeed ZeRO-2)
```bash
accelerate launch   --config_file configs/deepspeed_zero2.yaml   --num_processes 4   rl/trl/train_grpo.py   --model Qwen/Qwen2.5-Coder-7B-Instruct   --output-dir /outputs/grpo-7b   --max-steps 100   --num-generations 8   --per-device-batch 2   --grad-accum 2   --vllm-gpu-memory-utilization 0.40
```

> **⚠️ 배치 크기 주의사항:** `(per-device-batch * grad-accum * num_gpus)` 값은 반드시 `--num-generations`로 나누어떨어져야 합니다.

---

### ② 주요 환경변수 목록

| 환경변수 | 필수 여부 | 예시 값 | 설명 |
| :--- | :---: | :--- | :--- |
| `SANDBOX_GATEWAY_URL` | 조건부 필수 | `http://gpu-sandbox-svc:8000` | Gateway 모드 사용 시 샌드박스 K8s Service 엔드포인트 |
| `SANDBOX_ROUTING_TABLE` | 조건부 필수 | `/etc/sandbox/routing.json` | Direct 모드 사용 시 런타임별 파드 주소를 담은 라우팅 설정 |
| `SANDBOX_TIMEOUT_SEC` | 선택 | `15` | 개별 커널 컴파일 및 벤치마킹 최대 대기 시간(초) |
| `HF_TOKEN` | 선택 | `hf_xxxxxxxxxxxx` | 비공개(Gated) 모델 다운로드 시 필요한 HuggingFace 토큰 |
| `HF_HOME` | 선택 | `/outputs/.cache/huggingface` | 모델 가중치 캐시 경로 (PVC 마운트 경로 권장) |
| `TOKENIZERS_PARALLELISM` | 자동 설정 | `false` | 멀티프로세싱 환경에서 토크나이저 교착 상태(Deadlock) 방지 |

---

## 5. 핵심 파이썬 패키지 구현 (`gpusandbox/` & `scripts/`)

### ① 샌드박스 클라이언트 (`gpusandbox/client.py`)
`gateway` 모드와 `direct` 라우팅 스냅샷 모드를 모두 지원하며, HTTP 병렬 호출 및 파드 크래시 시 재시도(Retry) 로직을 수행합니다.

```python
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import urllib.request
import urllib.error


@dataclass(frozen=True)
class RoutingTarget:
    runtime: str
    version: str
    address: str


class RoutingTable:
    def __init__(self, targets: list[RoutingTarget]):
        self.targets = targets

    @classmethod
    def from_file(cls, path: str) -> RoutingTable:
        raw = json.loads(Path(path).read_text())
        return cls([RoutingTarget(**item) for item in raw])

    def snapshot(self, runtime: str | None = None) -> RoutingTarget:
        candidates = [
            t for t in self.targets if runtime is None or t.runtime == runtime
        ]
        if not candidates:
            raise ValueError(f"No routing target available for runtime={runtime}")
        return candidates[0]


class SandboxClient:
    def __init__(
        self,
        gateway: str | None = None,
        routing: RoutingTable | None = None,
        timeout: float = 15.0,
        max_workers: int = 16,
    ):
        self.gateway = gateway
        self.routing = routing
        self.timeout = timeout
        self.max_workers = max_workers

    @classmethod
    def from_env(cls) -> SandboxClient:
        routing_path = os.getenv("SANDBOX_ROUTING_TABLE")
        gateway = os.getenv("SANDBOX_GATEWAY_URL", "http://127.0.0.1:8000")
        timeout = float(os.getenv("SANDBOX_TIMEOUT_SEC", "15.0"))
        routing = RoutingTable.from_file(routing_path) if routing_path else None
        return cls(gateway=None if routing else gateway, routing=routing, timeout=timeout)

    def _post_eval(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        for attempt in range(2):
            req = urllib.request.Request(
                f"{url.rstrip('/')}/eval",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 1:
                    return {
                        "compiled": False,
                        "correct": False,
                        "speedup": 0.0,
                        "error": f"sandbox_unreachable: {e}",
                    }
        return {"compiled": False, "correct": False, "speedup": 0.0, "error": "unknown"}

    def evaluate_batch(
        self,
        items: list[dict[str, Any]],
        runtime: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.routing is not None:
            target = self.routing.snapshot(runtime)
            base_url = target.address
        else:
            base_url = self.gateway or "http://127.0.0.1:8000"

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(self._post_eval, base_url, item) for item in items]
            return [f.result() for f in futures]
```

### ② 보상 채점기 (`gpusandbox/rewards.py`)
```python
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class KernelRewards:
    def __init__(
        self,
        client: Any,
        require_triton: bool = True,
        runtime: str | None = None,
        metrics_file: str | Path | None = None,
    ):
        self.client = client
        self.require_triton = require_triton
        self.runtime = runtime
        self.metrics_file = Path(metrics_file) if metrics_file else None
        self.batches = 0
        self._cached_batch_id = None
        self._cached_results: list[dict[str, Any]] = []

    @property
    def reward_funcs(self):
        return [self.format_reward, self.correctness_reward, self.speedup_reward]

    @staticmethod
    def _extract_code(text: str) -> str:
        match = re.search(r"```(?:python)?
(.*?)```", text, re.DOTALL)
        return match.group(1).strip() if match else text.strip()

    def _eval_batch_once(
        self, completions: list[str], task_ids: list[str]
    ) -> list[dict[str, Any]]:
        batch_key = tuple(completions)
        if self._cached_batch_id == batch_key:
            return self._cached_results

        payloads = [
            {
                "code": self._extract_code(c),
                "task_id": tid,
                "require_triton": self.require_triton,
            }
            for c, tid in zip(completions, task_ids)
        ]
        results = self.client.evaluate_batch(payloads, runtime=self.runtime)

        self._cached_batch_id = batch_key
        self._cached_results = results
        self.batches += 1

        if self.metrics_file:
            n = max(len(results), 1)
            summary = {
                "batch": self.batches,
                "count": len(results),
                "compile_rate": sum(1 for r in results if r.get("compiled")) / n,
                "correct_rate": sum(1 for r in results if r.get("correct")) / n,
                "mean_speedup": sum(float(r.get("speedup", 0.0)) for r in results) / n,
            }
            with self.metrics_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "
")

        return results

    def format_reward(self, completions: list[str], **kwargs) -> list[float]:
        scores = []
        for c in completions:
            has_block = "```python" in c and c.count("```") >= 2
            has_jit = "@triton.jit" in c if self.require_triton else "def " in c
            scores.append(1.0 if (has_block and has_jit) else (0.5 if has_block else 0.0))
        return scores

    def correctness_reward(
        self, completions: list[str], task_id: list[str], **kwargs
    ) -> list[float]:
        results = self._eval_batch_once(completions, task_id)
        scores = []
        for r in results:
            if not r.get("correct"):
                scores.append(0.0)
            elif self.require_triton and not r.get("has_triton", False):
                scores.append(0.0)
            else:
                scores.append(1.0)
        return scores

    def speedup_reward(
        self, completions: list[str], task_id: list[str], **kwargs
    ) -> list[float]:
        results = self._eval_batch_once(completions, task_id)
        scores = []
        for r in results:
            if not r.get("correct"):
                scores.append(0.0)
            else:
                speedup = float(r.get("speedup", 0.0))
                scores.append(min(max(speedup, 0.0), 2.0))
        return scores
```

### ③ 커널 문제 출제 데이터셋 (`gpusandbox/prompts.py`)
```python
from __future__ import annotations

TASKS = [
    {
        "task_id": "vec_add_l1",
        "level": 1,
        "prompt": (
            "Write a Triton kernel and Python wrapper `solve(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor` "
            "that computes elementwise `x + y` for 1D CUDA float32 tensors. Output inside ```python```."
        ),
    },
    {
        "task_id": "fused_silu_mul_l2",
        "level": 2,
        "prompt": (
            "Write a fused Triton kernel and wrapper `solve(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor` "
            "that computes `F.silu(x) * y` in a single memory pass for 2D CUDA float16 tensors. Output inside ```python```."
        ),
    },
]


def build_rows(max_level: int = 2, repeats: int = 64) -> list[dict]:
    selected = [t for t in TASKS if t["level"] <= max_level]
    rows = []
    for _ in range(repeats):
        for task in selected:
            rows.append({"prompt": task["prompt"], "task_id": task["task_id"]})
    return rows
```

### ④ 학습 완료 모델 병합 및 추론 검증 (`scripts/merge_and_eval.py`)
학습이 끝난 뒤 `/outputs/grpo/final`의 LoRA 어댑터를 원본 모델과 병합(Merge)하여 단일 모델로 저장하고 실제 커널 생성을 테스트합니다.

```python
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter-dir", default="/outputs/grpo/final")
    parser.add_argument("--merged-dir", default="/outputs/grpo/merged")
    args = parser.parse_args()

    print(f"Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    print(f"Merging LoRA adapter from: {args.adapter_dir}")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged_model = model.merge_and_unload()

    merged_model.save_pretrained(args.merged_dir)
    tokenizer.save_pretrained(args.merged_dir)
    print(f"Saved merged model to: {args.merged_dir}")

    prompt = (
        "Write a Triton kernel and Python wrapper `solve(x, y)` that computes elementwise `x + y` "
        "for 1D CUDA float32 tensors. Output inside ```python```."
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(merged_model.device)
    with torch.no_grad():
        outputs = merged_model.generate(**inputs, max_new_tokens=512, temperature=0.2)
    print("
--- Generated Kernel ---")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
```

---

## 6. 컨테이너 빌드 및 분산 학습 설정

### ① 트레이너 이미지 (`trainer/Dockerfile`)
```dockerfile
FROM vllm/vllm-openai:v0.7.3

WORKDIR /workspace

RUN pip install --no-cache-dir     "trl>=0.15.0"     "peft>=0.14.0"     "datasets>=3.2.0"     "accelerate>=1.3.0"     "deepspeed>=0.16.0"     "triton>=3.0.0"

COPY rl/ /workspace/rl/
COPY gpusandbox/ /workspace/gpusandbox/
COPY configs/ /workspace/configs/
COPY scripts/ /workspace/scripts/

ENV PYTHONPATH=/workspace
ENV TOKENIZERS_PARALLELISM=false

ENTRYPOINT ["python", "rl/trl/train_grpo.py"]
```

### ② 샌드박스 이미지 (`sandbox/Dockerfile` & `sandbox/server.py`)
```dockerfile
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential     && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi uvicorn[standard] pydantic triton

COPY server.py /app/server.py
RUN useradd -m -u 1000 sandbox && chown -R sandbox:sandbox /app
USER sandbox

ENV TRITON_CACHE_DIR=/tmp/triton_cache
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

```python
# sandbox/server.py
import json, os, subprocess, sys, tempfile
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
TIMEOUT_SEC = int(os.getenv("SANDBOX_TIMEOUT_SEC", "15"))

RUNNER_TEMPLATE =
