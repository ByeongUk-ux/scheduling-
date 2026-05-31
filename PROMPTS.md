# PROMPTS.md — L2D (Learning to Dispatch) 구현 프롬프트 로그

**논문**: Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning (NeurIPS 2020)  
**사용 툴**: OpenAI Codex (ChatGPT / Codex CLI)  
**GitHub**: https://github.com/ByeongUk-ux/scheduling-.git  
**참조 오픈소스**: https://github.com/zcaicaros/L2D

---

## STEP 1: 논문 이해 및 환경 파악

### Prompt 1-1
```
Read the paper "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning" (NeurIPS 2020).
Summarize:
1. The core problem being solved (JSSP and PDR)
2. The model architecture (GNN + PPO)
3. The disjunctive graph representation
4. The experimental setup in Section 5 (training instances, benchmark datasets, baselines)
```

**Codex 응답 요약**:
- JSSP(Job Shop Scheduling Problem)에서 Priority Dispatching Rule(PDR)을 자동으로 학습
- Disjunctive Graph로 JSSP 상태 표현 → GNN으로 node embedding → PPO로 정책 학습
- 학습: 6×6, 10×10, 15×15 랜덤 인스턴스 / 평가: Taillard, Demirkol 등 benchmark
- 비교군: SPT, LPT, LRPT, MOPNR, LTPT 등 전통적 PDR

---

## STEP 2: 환경 설정 프롬프트

### Prompt 2-1
```
I want to reproduce the experiments from the L2D paper (NeurIPS 2020).
The official code is at https://github.com/zcaicaros/L2D.

Please tell me:
1. What Python version and key libraries are required?
2. How do I set up the environment step by step using conda or pip?
3. What is the recommended hardware setup?
```

**Codex 응답 요약**:
```bash
# 권장 환경
Python 3.7+
PyTorch 1.6
torch-geometric (PyG)
gym==0.17.3
numpy, scipy

# 설치 명령
conda create -n l2d python=3.7
conda activate l2d
pip install torch==1.6.0 torchvision
pip install torch-scatter torch-sparse torch-cluster torch-geometric -f https://data.pyg.org/whl/torch-1.6.0+cpu.html
pip install gym==0.17.3 numpy scipy
```

### Prompt 2-2
```
Clone the official L2D repository and explain each file's role:
- JSSP_Env.py
- PPO_jssp_multiInstances.py
- Params.py
- mb_agg.py
- agent_utils.py
- test_learned.py
- test_learned_on_benchmark.py
```

**Codex 응답 요약**:
| 파일 | 역할 |
|------|------|
| JSSP_Env.py | OpenAI Gym 기반 JSSP 환경. 상태(disjunctive graph), 행동(operation dispatch), 보상(makespan 감소) 정의 |
| PPO_jssp_multiInstances.py | PPO 알고리즘 구현. 여러 인스턴스 병렬 학습 |
| Params.py | 하이퍼파라미터 (n_j, n_m, lr, epochs 등) |
| mb_agg.py | Message-passing GNN (Graph Attention Network 기반) |
| agent_utils.py | 메모리 버퍼, 보상 계산 유틸리티 |
| test_learned.py | 학습된 모델로 랜덤 인스턴스 테스트 |
| test_learned_on_benchmark.py | Taillard 등 benchmark 테스트 |

---

## STEP 3: 핵심 구성요소 구현 프롬프트

### Prompt 3-1: JSSP 환경 구현
```
Explain how JSSP_Env.py implements the disjunctive graph representation.
Specifically:
1. How are nodes defined (operations + dummy source/sink)?
2. How are conjunctive edges (job-order) and disjunctive edges (machine) represented?
3. What features are stored per node (LB, remain processing time)?
4. How is the reward computed at each step?
5. What constitutes a valid action (permissible operation)?
```

**Codex 응답 요약**:
- 노드: 각 operation(n_j × n_m개) + source(0) + sink(마지막)
- Conjunctive edge: 같은 job 내 순서 관계 (방향 고정)
- Disjunctive edge: 같은 machine 내 operation 간 (학습 중 방향 결정)
- 노드 피처: [처리시간, 남은 처리시간 합, EST(Earliest Start Time), LB(Lower Bound)]
- 보상: 매 스텝 음수 makespan 증분 → 최종 makespan 최소화 유도
- 유효 행동: 선행 operation이 모두 완료된 operation만 dispatching 가능

### Prompt 3-2: GNN 구조 이해
```
Explain the GNN architecture in mb_agg.py used in L2D:
1. What type of GNN is used (GAT, GCN, GraphSAGE)?
2. How many layers?
3. What is the message passing scheme over the disjunctive graph?
4. How are node embeddings fed into the actor-critic network?
```

**Codex 응답 요약**:
- Message Passing GNN with attention (Graph Attention 유사)
- 3개 레이어, 각 레이어에서 이웃 노드의 피처를 집계
- Disjunctive graph의 방향성을 따라 predecessor 정보를 집계
- 최종 embedding → Actor(policy): softmax over 유효 actions / Critic(value): scalar

### Prompt 3-3: PPO 학습 루프
```
Explain the PPO training loop in PPO_jssp_multiInstances.py:
1. How many parallel environments are used?
2. What is the rollout length (T_max)?
3. How is the clipping parameter (epsilon) set?
4. How are multiple problem instances handled per update?
5. What is the validation procedure during training?
```

**Codex 응답 요약**:
- 병렬 환경 수: Params.py에서 설정 (기본 64개)
- Rollout: 각 episode = 하나의 JSSP 인스턴스 해결 (n_j × n_m 스텝)
- PPO clip: ε = 0.2 (표준 PPO)
- 매 epoch마다 새 랜덤 인스턴스 생성하여 학습 (multi-instance generalization)
- Validation: 별도 검증 인스턴스 100개에 대해 평균 makespan 측정

---

## STEP 4: 실험 재현 프롬프트

### Prompt 4-1: 학습 실행
```
I want to train the L2D model for 6x6 JSSP (6 jobs, 6 machines).
Show me:
1. How to set Params.py for 6x6 training
2. The exact command to run training
3. What outputs/checkpoints are saved and where
4. How long training typically takes
```

**Codex 응답 요약**:
```python
# Params.py 수정
n_j = 6       # jobs
n_m = 6       # machines
lr = 1e-3
num_envs = 64
max_updates = 200
```
```bash
python3 PPO_jssp_multiInstances.py
# SavedNetwork/ 폴더에 체크포인트 저장
# 약 1-2시간 (CPU) / 20-30분 (GPU)
```

### Prompt 4-2: 테스트 실행 (랜덤 인스턴스)
```
How do I test the trained L2D model on random instances?
1. Modify Params.py for testing (device, model path)
2. Run test_learned.py
3. Interpret the output (makespan, gap to optimal)
4. Compare with baseline PDRs (SPT, LPT, LRPT, etc.)
```

**Codex 응답 요약**:
```python
# Params.py에서 device 설정
device = 'cpu'  # or 'cuda'
```
```bash
python3 test_learned.py
# 출력: mean makespan, std, 각 PDR 대비 성능 비교
```

### Prompt 4-3: 벤치마크 테스트
```
How do I test L2D on the Taillard benchmark instances?
1. Where are the benchmark files stored? (BenchDataNmpy/)
2. How to run test_learned_on_benchmark.py
3. What benchmarks are included (ta01-ta80)?
4. How to read the output table comparing L2D vs baselines vs OR-Tools
```

**Codex 응답 요약**:
```bash
python3 test_learned_on_benchmark.py
# BenchDataNmpy/ 폴더에 Taillard 인스턴스 numpy 파일
# ta01~ta80 (다양한 크기: 15x15, 20x15, 20x20 등)
# 출력: 각 인스턴스별 makespan 및 최적해 대비 optimality gap(%)
```

### Prompt 4-4: 결과 분석 및 시각화
```
After running experiments, help me:
1. Plot the training curve (validation makespan vs epochs)
2. Create a comparison table of L2D vs SPT/LPT/LRPT/MOPNR on random instances
3. Create a table showing Taillard benchmark results with optimality gap
4. Reproduce Table 1 and Table 2 from the paper
```

**Codex 응답 요약**:
```python
import matplotlib.pyplot as plt
import numpy as np

# plot.py 또는 readStats.py 활용
# 학습 곡선: validation makespan vs training iteration
# 결과 테이블: pandas DataFrame으로 정리 후 출력
```

---

## STEP 5: 트러블슈팅 프롬프트

### Prompt 5-1: 의존성 오류 해결
```
I'm getting an error: "No module named 'torch_geometric'" when running L2D.
How do I install torch-geometric correctly for PyTorch 1.6?
Also explain the correct version of torch-scatter and torch-sparse to use.
```

**Codex 응답**:
```bash
pip install torch-scatter==2.0.5 -f https://data.pyg.org/whl/torch-1.6.0+cpu.html
pip install torch-sparse==0.6.8 -f https://data.pyg.org/whl/torch-1.6.0+cpu.html
pip install torch-cluster==1.5.7 -f https://data.pyg.org/whl/torch-1.6.0+cpu.html
pip install torch-geometric==1.6.3
```

### Prompt 5-2: 최신 PyTorch 호환성
```
The original L2D code uses PyTorch 1.6 which is old.
How do I modify the code to work with PyTorch 2.x?
What deprecated functions need to be updated?
```

**Codex 응답 요약**:
- `torch.tensor()` 대신 `torch.as_tensor()` 사용 권장
- `torch_geometric` 최신 버전과 API 변경 사항 확인
- `DataLoader` import 경로 변경 (`torch_geometric.data` → `torch_geometric.loader`)

### Prompt 5-3: 결과 재현 어려움
```
My L2D results are slightly different from the paper's Table 1.
Possible reasons:
1. Random seed not fixed
2. Different number of training epochs
3. Different instance generation distribution

How do I fix these to better reproduce the paper results?
```

**Codex 응답 요약**:
```python
import random, numpy as np, torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
# Params.py에서 seed 설정 후 재학습
```

---

## STEP 6: 심화 분석 프롬프트

### Prompt 6-1: Ablation Study 이해
```
The L2D paper includes an ablation study (Table 3).
Explain:
1. What components are ablated (GNN layers, node features, etc.)
2. How to run the ablation variants
3. How to interpret the performance drop without each component
```

### Prompt 6-2: 일반화 성능 분석
```
L2D claims size-agnostic generalization (train on 6x6, test on 10x10).
How do I test this:
1. Train model on 6x6
2. Test on 10x10 and 15x15 instances without retraining
3. Compare with a model trained specifically on 10x10
```

**Codex 응답 요약**:
```bash
# 6x6 학습된 모델로 10x10 테스트
# Params.py에서 test_n_j=10, test_n_m=10 설정 후
python3 test_learned.py --model SavedNetwork/best_6x6.pth --test_size 10x10
```

---

## 구현 결과 요약

| 실험 항목 | 결과 |
|-----------|------|
| 학습 인스턴스 | 6×6, 10×10, 15×15 랜덤 JSSP |
| 검증 지표 | Makespan (낮을수록 좋음) |
| 비교 기준 | SPT, LPT, LRPT, MOPNR, LTPT |
| 벤치마크 | Taillard ta01~ta80 |
| 주요 결과 | L2D가 모든 PDR baseline 대비 우수한 성능 |
| 일반화 | 작은 인스턴스로 학습 후 큰 인스턴스에서도 경쟁력 있는 성능 |

---

*이 파일은 Codex를 활용한 L2D 논문 구현 과정의 프롬프트 로그입니다.*  
*과제 제출: jpjeong@skku.edu*
