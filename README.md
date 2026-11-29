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

- [ ] 과제 1. 공통 인프라 및 애플리케이션 뼈대
- [ ] 과제 2. 사내 규정 챗봇 (`/v1/chatbot`)
- [ ] 과제 3. 하이브리드 상품 추천 (`/v1/recommend`)
- [ ] 과제 4. RAGAS 정량 평가 및 회귀 검증 (`/v1/evaluations`)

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

```
.
├── pyproject.toml / uv.lock / .env.example
├── data/                 # korean_products.json(상품 1,000건), 규정 샘플 문서(lifespan에서 생성)
├── docs/images/          # README 캡처 이미지
└── src/
    ├── main.py           # FastAPI 엔트리포인트 (lifespan, 예외 핸들러, 라우터 등록)
    ├── shared/core/      # 공통 인프라 (설정, 로거, 팩토리, 응답 스키마, 예외 처리)
    ├── chatbot/          # 사내 규정 챗봇
    ├── recommend/        # 하이브리드 상품 추천
    └── evaluation/       # RAGAS 평가 및 회귀 검증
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

> TODO: Baseline과 Improved의 지표 비교표, 개선 원인 분석

### Golden QA 조회

![dataset](docs/images/04_dataset.png)

### vector_only 실행 → RETRIEVAL_FAILURE 진단

![run vector_only](docs/images/04_run_vector_only.png)

### 회귀 검증 (regression_passed: true)

![regression](docs/images/04_regression.png)
