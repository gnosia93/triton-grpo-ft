# Amazon EKS에서 AI 코드 실행 샌드박스를 구현하는 4가지 방식 (CPU & GPU 통합)

AI 에이전트나 강화학습(GRPO/RLVR) 파이프라인에서는 LLM이 생성한 임의의 코드(Untrusted Code)를 실시간으로 실행하고 채점해야 합니다. 워크로드가 **GPU 커널(Triton/CUDA) 실행인지, 일반 CPU 기반 코드(Python/Bash/SQL/데이터 분석) 실행인지**에 따라 Amazon EKS에서 선택할 수 있는 **4가지 샌드박스 아키텍처**를 비교합니다.

---

## 1. 한눈에 보는 4가지 샌드박스 방식 비교

| 비교 항목 | **방식 1: 표준 컨테이너 + OS 보안 강화 (`runc`)** | **방식 2: 유저스페이스 커널 격리 (`gVisor`)** | **방식 3: 경량 하드웨어 VM 격리 (`Kata + VFIO`)** | **방식 4: CPU 전용 마이크로VM / WASM** |
| :--- | :--- | :--- | :--- | :--- |
| **격리 메커니즘** | Namespaces + cgroups + `seccomp` + `subprocess` | 유저스페이스 커널(`runsc`)이 시스템 콜 가로채기 | 파드별 독립 미니 OS 커널 + QEMU/KVM | Firecracker 마이크로VM / Kata-CPU / WebAssembly |
| **지원 워크로드** | CPU & GPU 모두 지원 | **CPU & GPU 모두 지원 (`nvproxy`)** | **GPU 전용 (최고 보안)** | **CPU 전용 (초고속·초저비용)** |
| **보안 격리 수준** | 낮음 ~ 중간 (호스트 커널 공유) | **높음** (호스트 커널 직접 접근 차단) | **최상** (하드웨어 가상화 수준 완전 격리) | **높음 ~ 최상** (독립 커널 또는 샌드박스 런타임) |
| **EKS 노드 요구사항** | 일반 EC2 (CPU/GPU) | 일반 EC2 (CPU/GPU) | **베어메탈 인스턴스 필수 (`g5.metal` 등)** | 일반 CPU EC2 (`c6i`, `m6i` 등) |
| **파드 부팅 속도** | 매우 빠름 (`< 0.5초`) | 빠름 (`0.5 ~ 1초`) | 느림 (`2 ~ 5초`, 미니 OS 및 장치 매핑) | **초고속 (`0.01 ~ 0.2초`)** |
| **추천 사용처** | 내부 개발망, 로컬/CI 배관 검증 | **프로덕션 GPU 커널 채점 (가장 균형 잡힌 표준)** | 외부 공개 GPU 멀티테넌트 SaaS, 최고 규제 환경 | **코딩 에이전트, 알고리즘·SQL·데이터 분석 채점** |

---

## 2. 방식별 상세 아키텍처 및 구현 포인트

### 방식 1: 표준 컨테이너 + OS 보안 강화 (`runc` + `subprocess`)
쿠버네티스의 기본 런타임(`runc`)을 그대로 사용하되, 파드 내부에서 별도의 자식 프로세스를 띄우고 리눅스 보안 옵션과 네트워크 정책을 극대화하는 방식입니다.

* **아키텍처 구조:**
  ```text
  [EKS Worker Node (EC2)]
   └── [Pod (runc)] ──▶ FastAPI 서버 ──▶ subprocess.run() (CPU/메모리/시간 제한)
         └── 호스트 Linux 커널 직접 공유
  ```
* **장점:** 별도 런타임 설치 없이 기존 EKS/Karpenter 환경을 그대로 사용하며, 연산 오버헤드가 `0%`입니다.
* **단점:** 호스트 OS 커널을 공유하므로, AI가 짠 불량 코드가 커널 버그를 건드리면 **EC2 노드 전체가 커널 패닉(Kernel Panic)으로 다운**될 위험이 있습니다.
* **필수 방어 설정:**
  * `NetworkPolicy`로 외부 인터넷 및 AWS IMDS(`169.254.169.254`) 접근을 원천 차단합니다.
  * `securityContext` (`runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`)를 강제합니다.

---

### 방식 2: 유저스페이스 커널 기반 격리 (`gVisor` / `runsc`) — ⭐ GPU/범용 표준 추천
Google이 오픈소스로 개발한 **gVisor**를 쿠버네티스 `RuntimeClass`로 등록하여 사용하는 방식입니다. 컨테이너와 호스트 OS 사이에 **Go 언어로 작성된 가짜(유저스페이스) 리눅스 커널(`runsc`)**을 끼워 넣어 호스트 커널과의 직접 접촉을 차단합니다.

* **아키텍처 구조:**
  ```text
  [EKS Worker Node (일반 GPU EC2: g5.xlarge 등)]
   └── [Pod (runtimeClassName: gvisor)]
         ├── 앱 / Triton 커널 ──▶ gVisor 유저스페이스 커널 (시스템 콜 필터링)
         └── GPU 호출 ─────────▶ nvproxy ──▶ 호스트 NVIDIA 드라이버
  ```
* **장점:**
  * **일반 EC2 지원:** 가상머신(VM)이 아니므로 일반 CPU/GPU 인스턴스(`g5.xlarge` 등)에서 중첩 가상화 제약 없이 즉시 돌아갑니다.
  * **GPU 프록시(`nvproxy`) 내장:** GPU 연산 호출을 안전하게 중계하므로 Triton/CUDA 커널을 실행하면서도 네이티브에 근접한 속도를 냅니다.
  * **빠른 자가 치유(Self-Healing):** 불량 커널로 파드가 죽더라도 부팅 오버헤드가 적어 1초 이내에 새 파드로 복구됩니다.
* **단점:** 파일 I/O나 시스템 콜이 매우 빈번한 작업에서는 미세한 CPU 오버헤드가 발생합니다.

---

### 방식 3: 경량 가상머신 기반 하드웨어 격리 (`Kata Containers + VFIO`) — GPU 최고 보안
각 파드마다 초경량 하이퍼바이저(QEMU / Cloud Hypervisor)를 통해 **독립된 리눅스 커널을 가진 미니 가상머신(VM)**을 띄우고, 물리 GPU를 PCIe 단위로 직결(VFIO Passthrough)하는 방식입니다.

* **아키텍처 구조:**
  ```text
  [EKS Bare-Metal Node (g5.metal, p4d.24xlarge 등)]
   ├── 호스트 OS (NVIDIA 드라이버 미설치, VFIO 바인딩만 수행)
   └── [Pod (runtimeClassName: kata-qemu-nvidia-gpu)]
         └── [격리된 미니 VM (독립 Linux 커널 + 내부 NVIDIA 드라이버)]
               └── 물리 GPU 직결 (PCIe VFIO Passthrough: https://nvidia.com)
  ```
* **장점:** 파드마다 OS 커널이 완전히 분리되어 커널 패닉이 호스트로 전파되지 않으며, GPU 연산 성능이 100% 네이티브와 동일합니다.
* **단점 (AWS EKS 제약):** 일반 EC2는 이미 VM이므로 GPU 재전달(2차 패스스루)을 위해 **베어메탈 인스턴스(`g5.metal` 등)**가 필수이며, GPU Time-Slicing/MIG 공유가 불가능합니다.

---

### 방식 4: CPU 전용 초경량 격리 (Firecracker 마이크로VM / Kata-CPU / WebAssembly) — ⭐ CPU 전용 추천
GPU 커널이 필요 없는 **일반 Python 알고리즘, SQL, Bash, 데이터 분석(Pandas) 에이전트 채점**이라면 비싼 GPU 대신 CPU 전용 초경량 격리 기술을 쓰는 것이 비용과 속도 면에서 압도적으로 유리합니다.

#### 세부 구현 옵션 2가지

1. **Firecracker / Kata-CPU (중첩 가상화 기반 마이크로VM)**
   * **원리:** GPU 패스스루가 빠지면 일반 EC2(`c6i.xlarge`, `m6i.2xlarge` 등)에서도 하드웨어 중첩 가상화(`/dev/kvm`) 또는 Firecracker를 통해 파드마다 독립된 리눅스 커널을 가진 초경량 VM을 띄울 수 있습니다.
   * **장점:** 부팅 속도가 **0.1~0.2초** 수준으로 매우 빠르고, 파드마다 독립 커널을 가지므로 보안 격리 수준이 가상머신급으로 높습니다.
   * **활용:** 리눅스 패키지(`pip install`, `gcc`, `bash`)를 자유롭게 실행해야 하는 SWE-bench 스타일의 코딩 에이전트 샌드박스에 최적입니다.

2. **WebAssembly (`WasmEdge` / `Spin` + `RuntimeClass`)**
   * **원리:** OS나 가상머신을 띄우지 않고, 컴파일된 Wasm 바이트코드를 메모리 격리(Capability-based Security)된 런타임 위에서 직접 실행합니다.
   * **장점:** 콜드 스타트(부팅) 시간이 **수 밀리초(ms)**에 불과하며, 일반 CPU 노드 1대에 **수천 개의 샌드박스 파드를 동시에 실행**할 수 있어 인프라 비용이 극단적으로 저렴합니다.
   * **단점:** C 확장 모듈이 많은 무거운 파이썬 라이브러리(PyTorch, SciPy 등) 실행에는 제약이 있어 순수 연산·로직·스크립트 채점에 적합합니다.

---

## 3. 워크로드별 최종 선택 가이드

1. **GPU 커널(Triton/CUDA) 강화학습 — 가성비 + 보안 + 속도 균형:**
   👉 **방식 2 (`gVisor` + `nvproxy` + GPU Time-Slicing)**
2. **GPU 커널 강화학습 — 최고 수준의 보안 규제 및 멀티테넌트 격리:**
   👉 **방식 3 (`Kata Containers` + Karpenter 베어메탈 온디맨드 풀)**
3. **CPU 기반 범용 코딩 에이전트 (Python 라이브러리, Bash, Git 등 자유 실행):**
   👉 **방식 4-A (`Firecracker` 또는 `Kata-CPU` 마이크로VM)**
4. **CPU 기반 초고속 대량 채점 (알고리즘, 로직 검증, 경량 스크립트):**
   👉 **방식 4-B (`WebAssembly` 런타임)**
5. **폐쇄망 내부 연구 및 빠른 파이프라인 배관 검증:**
   👉 **방식 1 (`runc` + `NetworkPolicy` + `subprocess`)**
