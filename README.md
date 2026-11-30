# RAG 통합 시스템 구축 및 정량 평가 (CH4 평가 과제)

FastAPI · LangChain · PGVector 기반 엔터프라이즈 RAG API.
사내 규정 챗봇, 하이브리드 상품 추천, RAGAS 정량 평가를 하나의 API 서버로 구현합니다.

## 기술 스택

| 구분                   | 사용 기술                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------- |
| Language / 패키지 관리 | Python 3.13, uv                                                                        |
| Web Framework          | FastAPI, Uvicorn                                                                       |
| LLM / RAG              | LangChain, `init_chat_model` (gpt-5-mini, `reasoning_effort="low"`), OpenAI Embeddings |
| Vector DB              | PostgreSQL + pgvector (`langchain-postgres` PGVector)                                  |
| 검색                   | rank-bm25 (BM25Okapi) + 벡터 검색, RRF 결합                                            |
| 평가                   | RAGAS, HuggingFace `datasets`                                                          |

## 진행 상황

- [x] 과제 1. 공통 인프라 및 애플리케이션 뼈대
- [x] 과제 2. 사내 규정 챗봇 (`/v1/chatbot`)
- [x] 과제 3. 하이브리드 상품 추천 (`/v1/recommend`)
- [x] 과제 4. RAGAS 정량 평가 및 회귀 검증 (`/v1/evaluations`)

## 실행 방법

모든 명령은 **저장소 루트**에서 실행합니다. (`data/` 경로가 루트 기준)

```bash
# 1. 의존성 설치 (pyproject.toml + uv.lock 기준)
uv sync

# 2. 환경변수 설정 (.env.example을 복사한 뒤 OPENAI_API_KEY 입력)
cp .env.example .env

# 3. pgvector가 포함된 PostgreSQL 실행
docker run -d --name rag-pgvector \
  -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag_db \
  -p 5432:5432 pgvector/pgvector:pg17

# 4. pgvector 확장 활성화 (최초 1회)
docker exec -it rag-pgvector psql -U postgres -d rag_db \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 5. 서버 실행 (src를 import 기준 경로로 지정)
uv run uvicorn main:app --app-dir src --reload
```

Swagger UI: http://localhost:8000/docs

## 프로젝트 구조

### 아키텍처 다이어그램

![architecture](docs/images/00_architecture.png)

> 파란색: 공통 인프라(`shared/core`, `main.py`) · 노란색: 사내 규정 챗봇 · 초록색: 하이브리드 상품 추천 · 빨간색: RAGAS 평가 및 회귀 검증
> 모든 도메인 모듈은 `vector_store.py` 팩토리를 통해서만 LLM·임베딩·PGVector에 접근합니다.
> (생성: [gitdiagram](https://gitdiagram.com/mjlee0914/rag-enterprise-api-assignment))

### 디렉터리

```
.
├── pyproject.toml / uv.lock / .env.example
├── data/                 # korean_products.json(상품 1,000건), eval_golden_dataset.json, 규정 샘플 문서(lifespan에서 생성)
├── docs/images/          # README 캡처 이미지
└── src/
    ├── main.py           # FastAPI 엔트리포인트 (lifespan, 예외 핸들러, 라우터 등록)
    ├── shared/core/      # 공통 인프라 (설정, 로거, 팩토리, 응답 스키마, 예외 처리)
    └── v1/
        ├── chatbot/      # 사내 규정 챗봇
        ├── recommend/    # 하이브리드 상품 추천
        └── evaluations/  # RAGAS 평가 및 회귀 검증
```

---

## 1. 공통 인프라 및 애플리케이션 뼈대

- `uv` (`[tool.uv] package = false`) 기반 환경 구성
- `get_llm()` / `get_embeddings()` / `get_vector_store()` / `get_raw_db_connection()`이 벤더 클래스가 아닌 추상 타입(`BaseChatModel`, `Embeddings`, `VectorStore`, `Protocol`)을 반환 → 환경변수만 바꿔 구현체 교체 가능
- `APIResponse[T]` 제네릭 표준 응답 + 3단계 전역 예외 처리 (비즈니스 예외 / 422 검증 실패 / 500 시스템 오류)

> TODO: 설계하면서 고민한 점을 직접 정리 (예: 왜 추상 타입으로 반환했는지, 422 에러를 필드별로 매핑한 이유)

### lifespan 초기화 로그

![lifespan log](docs/images/01_lifespan_log.png)

### 422 검증 실패 → APIResponse.fail

![422 response](docs/images/01_validation_422.png)

---

## 2. 사내 규정 챗봇

| Method | Endpoint                      | 설명                                                   |
| ------ | ----------------------------- | ------------------------------------------------------ |
| POST   | `/v1/chatbot/chunks/preview`  | 청크 크기(small/large)별 분할 결과 비교                |
| POST   | `/v1/chatbot/documents/index` | SHA-256 해시 기반 증분 인덱싱 (신규·변경 청크만 적재)  |
| POST   | `/v1/chatbot/ask`             | 부서 Pre-filter + 실제 인용한 출처만 반환하는 질의응답 |

> TODO: 청크 크기 비교 결과와 선택 이유

### 청킹 프리뷰

![chunk preview](docs/images/02_chunks_preview.png)

### 증분 인덱싱 (1차 적재 / 2차 호출 시 스킵)

![index 1st](docs/images/02_index_first.png)
![index 2nd](docs/images/02_index_second_skipped.png)

### 출처 표기 질의응답

![ask](docs/images/02_ask.png)

---

## 3. 하이브리드 상품 추천

| Method | Endpoint                      | 설명                                                 |
| ------ | ----------------------------- | ---------------------------------------------------- |
| POST   | `/v1/recommend/catalog/sync`  | 상품 1,000건을 100건 배치로 증분 적재 (중복 ID 스킵) |
| POST   | `/v1/recommend/search/hybrid` | BM25 + PGVector 코사인 결과를 가중치 RRF로 결합      |
| POST   | `/v1/recommend/personalized`  | 활동 로그 기반 Query Rewrite + 2단계 Re-ranking      |

> TODO: 모델코드(예: `16ZD90SP-KR0193`) 토크나이저를 어떻게 설계했는지

### 카탈로그 동기화 (1차 1,000건 적재 / 2차 1,000건 스킵)

![sync 1st](docs/images/03_sync_first.png)
![sync 2nd](docs/images/03_sync_second_skipped.png)

### 모델코드 하이브리드 검색 (1위 랭크)

![hybrid](docs/images/03_hybrid_search.png)

### 개인화 추천

![personalized](docs/images/03_personalized.png)

---

## 4. RAGAS 정량 평가 및 회귀 검증

| Method | Endpoint                     | 설명                                                           |
| ------ | ---------------------------- | -------------------------------------------------------------- |
| GET    | `/v1/evaluations/dataset`    | Golden QA 평가셋 조회 (exact_keyword / single_hop / multi_hop) |
| POST   | `/v1/evaluations/run`        | 모드별 RAGAS 4대 지표 측정 + 실패 유형·처방 진단               |
| POST   | `/v1/evaluations/regression` | Baseline(vector_only) vs Improved(hybrid_rerank) 회귀 검증     |

### 회귀 검증 결과 (Golden QA 9문항)

| 지표              | Baseline (vector_only) | Improved (hybrid_rerank) | improvement_delta |
| ----------------- | ---------------------- | ------------------------ | ----------------- |
| context_precision | 0.4815                 | **0.8981**               | **+0.4166**       |
| context_recall    | 0.3333                 | **0.6667**               | **+0.3334**       |
| faithfulness      | 0.8000                 | **0.9048**               | +0.1048           |
| answer_relevancy  | 0.5264                 | **0.6916**               | +0.1652           |

위 표는 2회차 결과입니다. 같은 코드와 같은 9문항으로 회귀 검증을 4회 실행했고, 결과는 아래와 같습니다.

| 회차 | precision delta | recall delta | faithfulness delta | relevancy delta | regression_passed |
| ---- | --------------- | ------------ | ------------------ | --------------- | ----------------- |
| 1    | +0.46           | +0.44        | +0.07              | +0.06           | true              |
| 2    | +0.42           | +0.33        | +0.10              | +0.17           | true              |
| 3    | +0.47           | +0.44        | **-0.03**          | +0.09           | **false**         |
| 4    | +0.39           | +0.33        | -0.01              | +0.07           | true              |

- **precision과 recall**: 4회 모두 +0.33 이상 상승했습니다. 하이브리드 검색으로 검색 품질이 좋아진 것은 일관되게 확인됩니다.
- **faithfulness**: -0.03에서 +0.10 사이를 오갔습니다. 두 모드의 차이가 LLM 채점의 분산보다 작아서, faithfulness가 개선됐다고 단정할 근거는 약합니다. 3회차는 이 분산 때문에 허용 기준(-0.02)을 넘어 `false`가 나왔습니다. 결과를 맞추려고 기준을 완화하지는 않았습니다.

**개선 원인 분석**

- **precision과 recall 상승**: 같은 라인업에 파생 모델이 수십 개씩 있어서(예: `SM-X920N` 39개, `SDSSDE81-2T00` 39개), 벡터 검색만으로는 비슷한 파생 모델이 섞여 들어옵니다. vector_only에서는 9문항 중 8문항이 `RETRIEVAL_FAILURE`로 진단됐습니다. 하이브리드 검색은 BM25 모델코드 매칭, 카테고리·예산 Pre-filter, Re-ranking으로 정답 모델을 상위에 올립니다.
- **answer_relevancy 상승**: 두 모드가 같은 답변 프롬프트를 쓰므로 생성 단계의 조건은 같습니다. 검색 문맥의 품질이 좋아진 것이 답변이 질문에 맞는 정도에 반영됐습니다(4회 모두 +0.06 이상).
- **faithfulness는 개선 폭이 작음**: vector_only도 "문맥만 참고하라"는 같은 프롬프트를 쓰기 때문에, 엉뚱한 상품이 검색되더라도 그 문맥 안에서는 충실하게 답합니다. 그래서 faithfulness는 두 모드 모두 0.8~0.9로 비슷합니다. 더 올리려면 검색이 아니라 답변 프롬프트와 출력 스키마 제약을 강화해야 합니다.

**context_recall과 answer_relevancy가 1에 못 미치는 이유**

hybrid_rerank를 단독으로 실행해서 문항별 점수를 확인했습니다(평균 recall 0.7778, relevancy 0.7136).

- **context_recall**: 문항별 점수가 0 또는 1로 갈렸습니다. 9문항 중 7문항은 1.0이고, 교안에서 가져온 QA-002와 QA-003만 0.0이었습니다. 두 문항 모두 검색보다 `ground_truth` 쪽에 원인이 있습니다.
  - QA-002: 질문은 "KVM 스위치 지원" 모니터를 요구합니다. 그런데 정답지에 있는 `27UQ850V-KR0058`은 실제 데이터에 KVM 스펙이 없습니다. Re-ranker가 질문 조건을 제대로 따질수록 이 모델은 문맥에서 빠지고, recall은 0이 됩니다.
  - QA-003: 정답지에 "TS4 라인업(예: `KR0032`, `KR0064` 등)"처럼 예시 모델이 적혀 있습니다. TS4 파생 모델은 수십 개라서, 검색은 조건에 맞는 다른 TS4 모델(`KR0008`, `KR0160` 등)을 가져옵니다. RAGAS는 "예시"의 의미를 고려하지 않고, 정답지의 모델코드가 문맥에 없다는 이유로 미지원 판정을 내립니다.
  - 두 정답지 모두 한 문장이라서 RAGAS가 문장 단위로 채점할 때 부분 점수 없이 0점이 됩니다.
- **answer_relevancy**: 답변만 보고 LLM이 역으로 만든 질문과 원래 질문 사이의 임베딩 유사도입니다. 같은 의미라도 표현이 다르면 1.0이 되기 어렵기 때문에, 구조적으로 만점이 나오기 어려운 지표입니다.
  - 가장 높은 문항: QA-005(0.96). 모델코드의 스펙만 묻는 짧은 질문입니다.
  - 가장 낮은 문항: QA-009(0.45). "야외 촬영 데이터를 백업할 거라" 같은 사용 맥락이 들어간 긴 질문입니다. 답변은 스펙 위주라서, 역생성한 질문에 이 맥락이 빠지고 유사도가 떨어집니다.
- **해석**: 이 과제의 목적은 절대 점수가 아니라 같은 평가셋에서 Baseline 대비 개선 폭(`improvement_delta`)을 보는 것입니다. 두 모드를 같은 기준으로 측정했으므로 비교 결과는 유효합니다. 정답지 오류(QA-002)와 예시형 정답지(QA-003)를 정리하는 것은 추후 개선 과제로 남겨 둡니다.

### 평가 신뢰성 개선

**1. Golden QA 3문항 → 9문항 확장**

처음 3문항으로 회귀 검증을 했을 때는, 같은 코드로 다시 실행해도 결과가 달라졌습니다.

| 실행        | faithfulness delta | answer_relevancy delta | regression_passed |
| ----------- | ------------------ | ---------------------- | ----------------- |
| 3문항 · 1회 | +0.09              | +0.24                  | true              |
| 3문항 · 2회 | +0.04              | -0.004                 | true              |
| 3문항 · 3회 | **-0.05**          | +0.05                  | **false**         |

문항이 3개면 LLM 채점에서 한 문항만 다르게 판정돼도 평균이 크게 움직입니다. 그래서 키보드, 외장SSD, 오디오, 마우스, 태블릿 카테고리로 6문항(QA-004~009)을 추가해서 유형별 3문항씩 9문항으로 늘렸습니다.

- `ground_truth`는 `korean_products.json`의 실제 값(모델코드, 가격, 스펙)만으로 작성했습니다.
- 모델코드 존재 여부, 카테고리 일치, 정답 가격 ≤ `max_budget`을 스크립트로 검증했습니다.
- 확장 후에는 precision, recall, relevancy delta가 4회 모두 양수로 유지됐습니다. faithfulness는 위 표처럼 0 근처에서 흔들려서, 문항을 더 늘리거나 여러 번 실행한 평균을 보는 것이 다음 개선 과제입니다.

**2. NaN(결측치) 처리**

RAGAS는 `raise_exceptions=False`일 때 채점에 실패한 지표를 NaN으로 남깁니다. NaN은 어떤 비교(`<`, `>=`)를 해도 `False`이고 truthy라서 `x or 0.0`으로도 걸러지지 않습니다. 그 결과 실패 진단 로직이 모든 조건을 지나쳐 **채점에 실패한 샘플을 `PASS`로 오판**하는 문제가 있었습니다.

- `metrics_runner.py`에 `_safe_score()`를 추가해서 None과 NaN을 0.0으로 바꾸고, 정상 값은 소수점 4자리로 반올림합니다.
- 결측 지표는 0점 → `FAILURE`로 분류되도록 해서, "측정 실패 = 합격"이 되지 않게 했습니다.

| 입력              | 수정 전 진단  | 수정 후 진단        |
| ----------------- | ------------- | ------------------- |
| 4개 지표 모두 NaN | `PASS` (오판) | `RETRIEVAL_FAILURE` |

### Golden QA 조회

![dataset](docs/images/04_dataset.png)

### vector_only 실행 → RETRIEVAL_FAILURE 진단

![run vector_only](docs/images/04_run_vector_only.png)

### 회귀 검증 (regression_passed: true)

![regression](docs/images/04_regression.png)
