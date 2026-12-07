# Triton GPU 커널 생성 AI 강화학습 (GRPO on EKS) 완전 가이드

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

### 주요 코드 설계 포인트 (`rl/trl/train_grpo.py`)
* **단일 GPU 메모리 최적화 (`colocate` & `sleep_mode`):** 추론용 `vLLM`과 학습용 `Trainer`가 한 GPU를 공유하되, 역전파 시 `vLLM`을 절전 모드(`vllm_enable_sleep_mode=True`)로 전환해 OOM을 방지합니다.
* **공정한 속도 측정 (`Routing Snapshot`):** 한 배치의 모든 코드가 동일한 GPU/CUDA 환경에서 실행되도록 라우팅 스냅샷을 고정합니다.
* **장애 복구 (`latest_checkpoint`):** 노드 교체 시 가장 최근 체크포인트(`checkpoint-*`)를 자동 탐색해 이어서 학습합니다.
* **로컬 배관 점검 (`--dry-run`):** GPU나 vLLM 없이 CPU와 초소형 모델(`SmolLM2-135M`)만으로 전체 파이프라인 통신을 2스텝 테스트합니다.

---

## 4. 실행 명령어 및 환경변수 가이드

### ① 실행 명령어 (`rl/trl/train_grpo.py`)

#### 1) 로컬 CPU 배관 점검 (`--dry-run`)
비싼 GPU나 vLLM 없이 로컬 루프백(CPU 샌드박스) 환경에서 전체 통신과 학습 루프가 에러 없이 도는지 2스텝만 검증합니다.
```bash
python rl/trl/train_grpo.py \
  --dry-run \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --output-dir /tmp/grpo-dryrun
```

#### 2) 실전 GPU 학습 실행 (기본 설정)
`Qwen2.5-Coder-1.5B-Instruct` 모델로 레벨 1~2 커널 문제를 60스텝 동안 학습합니다.
```bash
python rl/trl/train_grpo.py \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --output-dir /outputs/grpo \
  --max-steps 60 \
  --max-level 2 \
  --num-generations 8 \
  --per-device-batch 4 \
  --grad-accum 4
```

#### 3) 커스텀 가중치 및 특정 런타임 지정 실행
정확성(`1.0`)과 속도 향상(`0.8`) 비중을 높이고, 특정 샌드박스 런타임(`gvisor`)을 강제 지정할 때 사용합니다.
```bash
python rl/trl/train_grpo.py \
  --output-dir /outputs/grpo-fast \
  --max-steps 100 \
  --reward-weights "0.1,1.0,0.8" \
  --runtime gvisor \
  --vllm-gpu-memory-utilization 0.35
```

> **⚠️ 배치 크기 주의사항:** `(per-device-batch * grad-accum)` 값은 반드시 `--num-generations`로 나누어떨어져야 합니다. (기본값: `4 * 4 = 16`, `16 % 8 == 0` → 스텝당 2개 프롬프트 처리)

---

### ② 주요 환경변수 목록

| 환경변수 | 필수 여부 | 예시 값 | 설명 |
| :--- | :---: | :--- | :--- |
| `SANDBOX_GATEWAY_URL` | 조건부 필수 | `http://gpu-sandbox-svc:8000` | Gateway 모드 사용 시 샌드박스 K8s Service 엔드포인트 |
| `SANDBOX_ROUTING_TABLE` | 조건부 필수 | `/etc/sandbox/routing.json` (또는 Redis URL) | Direct 모드 사용 시 런타임별 파드 주소를 담은 라우팅 설정 |
| `SANDBOX_TIMEOUT_SEC` | 선택 | `15` | 개별 커널 컴파일 및 벤치마킹 최대 대기 시간(초) |
| `HF_TOKEN` | 선택 | `hf_xxxxxxxxxxxx` | 비공개(Gated) 모델 다운로드 시 필요한 HuggingFace 토큰 |
| `HF_HOME` | 선택 | `/outputs/.cache/huggingface` | 모델 가중치 캐시 경로 (PVC 마운트 경로 권장) |
| `TOKENIZERS_PARALLELISM` | 자동 설정 | `false` | 멀티프로세싱 환경에서 토크나이저 교착 상태(Deadlock) 방지 |

---

## 5. GPU 샌드박스 컨테이너 구현 (`sandbox/`)

AI가 생성한 불량 커널이 GPU 메모리 오류(`Illegal memory access`)를 일으켜도 메인 서버가 죽지 않도록 **별도 자식 프로세스(`subprocess`)로 격리 실행**하고, 치명적 CUDA 컨텍스트 오염 감지 시 **파드를 자폭시켜 K8s가 자동 복구**하도록 설계합니다.

### ① `sandbox/Dockerfile`
```dockerfile
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel

WORKDIR /app

# Triton JIT 컴파일에 필요한 gcc 및 기본 유틸리티 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir fastapi uvicorn[standard] pydantic triton

COPY server.py /app/server.py

# 보안을 위해 비루트(non-root) 사용자로 실행
RUN useradd -m -u 1000 sandbox && chown -R sandbox:sandbox /app
USER sandbox

ENV TRITON_CACHE_DIR=/tmp/triton_cache
EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

### ② `sandbox/server.py` (FastAPI 격리 채점 워커)
```python
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
TIMEOUT_SEC = int(os.getenv("SANDBOX_TIMEOUT_SEC", "15"))

# 자식 프로세스 내부에서 실행될 실제 컴파일·정답검증·벤치마킹 하네스
RUNNER_TEMPLATE = """
import json, time, traceback, torch

try:
    with open("candidate.py", "r") as f:
        code = f.read()

    has_triton = "@triton.jit" in code
    ns = {}
    exec(code, ns)

    # 기준(Reference) 함수와 후보(Candidate) 함수 실행 및 정확성·속도 비교
    # (실제 구현 시 문제별 test_inputs와 ref_fn을 주입하여 검증)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # ... 커널 실행 및 벤치마킹 루프 ...
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(json.dumps({
        "compiled": True,
        "correct": True,
        "has_triton": has_triton,
        "elapsed_ms": elapsed_ms,
        "error": None
    }))
except Exception as e:
    print(json.dumps({
        "compiled": False,
        "correct": False,
        "has_triton": False,
        "elapsed_ms": 0.0,
        "error": traceback.format_exc()[-500:]
    }))
"""


class EvalRequest(BaseModel):
    code: str
    task_id: str
    require_triton: bool = True


@app.get("/healthz")
def healthz():
    # CUDA 드라이버가 정상 응답하는지 확인 (오염 시 K8s LivenessProbe가 파드 재시작)
    try:
        res = subprocess.run(
            [sys.executable, "-c", "import torch; assert torch.cuda.is_available(); torch.zeros(1, device='cuda')"],
            timeout=5,
            capture_output=True,
        )
        if res.returncode != 0:
            os._exit(1)
        return {"status": "ok"}
    except Exception:
        os._exit(1)


@app.post("/eval")
def evaluate_kernel(req: EvalRequest):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "candidate.py").write_text(req.code)
        (tmp / "runner.py").write_text(RUNNER_TEMPLATE)

        try:
            proc = subprocess.run(
                [sys.executable, "runner.py"],
                cwd=tmpdir,
                timeout=TIMEOUT_SEC,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return {"compiled": False, "correct": False, "speedup": 0.0, "error": "timeout"}

        # 자식 프로세스가 Segfault나 치명적 CUDA 에러로 비정상 종료된 경우
        if proc.returncode != 0:
            return {"compiled": False, "correct": False, "speedup": 0.0, "error": proc.stderr[-500:]}

        try:
            last_line = proc.stdout.strip().splitlines()[-1]
            return json.loads(last_line)
        except Exception:
            return {"compiled": False, "correct": False, "speedup": 0.0, "error": "invalid_output"}
```

---

## 6. EKS 인프라 및 런타임 격리 전략

### ① 컨테이너 격리 런타임 비교 (`RuntimeClass`)

| 런타임 | 격리 방식 | GPU 지원 | 특징 및 추천 여부 |
| :--- | :--- | :--- | :--- |
| **gVisor (`runsc`)** | 유저스페이스 커널 | **지원 (`nvproxy`)** | **가장 추천.** 일반 GPU EC2(`g5.xlarge` 등)에서 즉시 작동하며 재시작이 빠름 (`< 0.5초`) |
| **Kata Containers** | 경량 가상머신(KVM) | **지원 (VFIO 패스스루)** | 보안은 최강이나 PCIe 패스스루를 위해 **베어메탈 인스턴스(`g5.metal`)** 필수 |
| **Firecracker** | 마이크로VM | **미지원** | GPU 패스스루 불가로 트리톤 커널 실행에 사용 불가 |

### ② 비용 절감 핵심: NVIDIA GPU Time-Slicing
샌드박스 채점은 연산 시간이 짧고 VRAM을 소량(1~2GB)만 사용합니다. 물리 GPU 1장(예: 24GB A10G)을 **4개의 가상 GPU로 분할(Time-Slicing)**하면 **EC2 인스턴스 1대만으로 샌드박스 파드 4개를 동시에 운영**해 비용을 1/4로 줄일 수 있습니다. *(단, 속도 벤치마킹 시 경합을 줄이려면 전용 노드 또는 동시 실행 수 조절 권장)*

---

## 7. EKS 배포용 Kubernetes YAML 세트

### ① NVIDIA GPU Time-Slicing 설정 (`k8s/gpu-time-slicing.yaml`)
물리 GPU 1개를 쿠버네티스에 `4`개의 `nvidia.com/gpu` 리소스로 노출합니다.

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: time-slicing-config
  namespace: gpu-operator
data:
  any: |-
    version: v1
    flags:
      migStrategy: none
    sharing:
      timeSlicing:
        renameByDefault: false
        failRequestsGreaterThanOne: false
        resources:
          - name: nvidia.com/gpu
            replicas: 4
```
*적용 명령어:*
```bash
kubectl apply -f k8s/gpu-time-slicing.yaml
kubectl patch clusterpolicies.nvidia.com/cluster-policy \
  -n gpu-operator --type merge \
  -p '{"spec": {"devicePlugin": {"config": {"name": "time-slicing-config", "default": "any"}}}}'
```

---

### ② Karpenter `EC2NodeClass` & `NodePool` (`k8s/karpenter-gpu.yaml`)
트레이너용 노드(`g5.2xlarge`)와 샌드박스용 노드를 온디맨드로 자동 프로비저닝합니다.

```yaml
apiVersion: karpenter.k8s.aws/v1
kind: EC2NodeClass
metadata:
  name: gpu-al2023
spec:
  role: "KarpenterNodeRole-my-cluster"
  amiSelectorTerms:
    - alias: al2023@latest
  subnetSelectorTerms:
    - tags:
        karpenter.sh/discovery: "my-cluster"
  securityGroupSelectorTerms:
    - tags:
        karpenter.sh/discovery: "my-cluster"
  blockDeviceMappings:
    - deviceName: /dev/xvda
      ebs:
        volumeSize: 150Gi
        volumeType: gp3
---
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: gpu-workload-pool
spec:
  template:
    spec:
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: gpu-al2023
      taints:
        - key: "nvidia.com/gpu"
          effect: "NoSchedule"
      requirements:
        - key: "karpenter.k8s.aws/instance-family"
          operator: In
          values: ["g5", "g6"]
        - key: "karpenter.k8s.aws/instance-size"
          operator: In
          values: ["xlarge", "2xlarge"]
        - key: "karpenter.sh/capacity-type"
          operator: In
          values: ["on-demand", "spot"]
  disruption:
    consolidationPolicy: WhenEmpty
    consolidateAfter: 60s
```

> **💡 Kata Containers(베어메탈) 사용 시 변경점:** `NodePool`의 `requirements`에 `karpenter.k8s.aws/instance-hypervisor: ["bare-metal"]`를 추가하고, `template.metadata.labels`에 `nvidia.com/gpu.workload.config: "vm-passthrough"`를 추가한 뒤 드라이버가 없는 순정 Ubuntu AMI를 사용하세요. (단, Kata는 `nvidia.com/pgpu`를 쓰므로 Time-Slicing과 함께 사용할 수 없습니다.)

---

### ③ GPU 샌드박스 Deployment & Service (`k8s/sandbox-deployment.yaml`)
채점 요청을 병렬로 받아 격리 실행하는 워커 파드 4개와 내부 로드밸런서(Service)입니다.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: gpu-sandbox
  namespace: rl-triton
spec:
  replicas: 4
  selector:
    matchLabels:
      app: gpu-sandbox
  template:
    metadata:
      labels:
        app: gpu-sandbox
    spec:
      # 클러스터에 gVisor RuntimeClass가 등록된 경우 주석 해제
      # runtimeClassName: gvisor
      tolerations:
        - key: "nvidia.com/gpu"
          operator: "Exists"
          effect: "NoSchedule"
      containers:
        - name: sandbox-worker
          image: <YOUR_ECR_REPO>/gpu-sandbox:latest
          ports:
            - containerPort: 8000
          env:
            - name: SANDBOX_TIMEOUT_SEC
              value: "15"
          resources:
            requests:
              cpu: "2"
              memory: "6Gi"
              nvidia.com/gpu: 1
            limits:
              cpu: "4"
              memory: "8Gi"
              nvidia.com/gpu: 1
          livenessProbe:
            httpGet:
              path: /healthz
              port: 8000
            initialDelaySeconds: 10
            periodSeconds: 5
            failureThreshold: 2  # CUDA 컨텍스트 오염/먹통 시 빠르게 파드 재시작
---
apiVersion: v1
kind: Service
metadata:
  name: gpu-sandbox-svc
  namespace: rl-triton
spec:
  selector:
    app: gpu-sandbox
  ports:
    - protocol: TCP
      port: 8000
      targetPort: 8000
  type: ClusterIP
```

---

### ④ GRPO 트레이너 Job & PVC (`k8s/job-grpo.yaml`)
체크포인트 보존을 위한 공유 스토리지(PVC)와 학습 잡(Job) 정의입니다.

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: grpo-outputs-pvc
  namespace: rl-triton
spec:
  accessModes:
    - ReadWriteOnce
  storageClassName: gp3
  resources:
    requests:
      storage: 100Gi
---
apiVersion: batch/v1
kind: Job
metadata:
  name: train-grpo-triton
  namespace: rl-triton
spec:
  backoffLimit: 5  # 노드 장애/스팟 회수 시 자동 재시도 (latest_checkpoint로 이어받음)
  template:
    metadata:
      labels:
        app: grpo-trainer
    spec:
      restartPolicy: OnFailure
      tolerations:
        - key: "nvidia.com/gpu"
          operator: "Exists"
          effect: "NoSchedule"
      containers:
        - name: trainer
          image: <YOUR_ECR_REPO>/triton-rl-trainer:latest
          command:
            - python
            - rl/trl/train_grpo.py
            - --model=Qwen/Qwen2.5-Coder-1.5B-Instruct
            - --output-dir=/outputs/grpo
            - --max-steps=60
            - --num-generations=8
            - --per-device-batch=4
            - --grad-accum=4
            - --vllm-gpu-memory-utilization=0.35
          env:
            - name: SANDBOX_GATEWAY_URL
              value: "http://gpu-sandbox-svc:8000"
            - name: HF_HOME
              value: "/outputs/.cache/huggingface"
          resources:
            requests:
              cpu: "4"
              memory: "24Gi"
              nvidia.com/gpu: 1
            limits:
              cpu: "8"
              memory: "32Gi"
              nvidia.com/gpu: 1
          volumeMounts:
            - name: outputs
              mountPath: /outputs
            - name: dshm
              mountPath: /dev/shm  # PyTorch / vLLM 멀티프로세싱용 공유 메모리 확장
      volumes:
        - name: outputs
          persistentVolumeClaim:
            claimName: grpo-outputs-pvc
        - name: dshm
          emptyDir:
            medium: Memory
            sizeLimit: 8Gi
```

---

## 8. 배포 및 모니터링 순서

1. **네임스페이스 및 GPU Time-Slicing / Karpenter 설정:**
   ```bash
   kubectl create namespace rl-triton
   kubectl apply -f k8s/gpu-time-slicing.yaml
   kubectl apply -f k8s/karpenter-gpu.yaml
   ```
2. **샌드박스 파드 배포 및 헬스체크 확인:**
   ```bash
   kubectl apply -f k8s/sandbox-deployment.yaml
   kubectl get pods -n rl-triton -w
   ```
3. **GRPO 학습 잡 실행 및 실시간 로그 확인:**
   ```bash
   kubectl apply -f k8s/job-grpo.yaml
   kubectl logs -f job/train-grpo-triton -n rl-triton
   ```
4. **샌드박스 상세 채점 지표 모니터링:**
   학습 중 `/outputs/grpo/sandbox_metrics.jsonl` 파일에서 스텝별 **컴파일 성공률, 정답률, 평균 속도 향상 배율(Speedup)** 추이를 추적합니다.
