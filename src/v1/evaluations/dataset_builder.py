import json
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from shared.core.vector_store import get_llm
from v1.evaluations.schemas import EvalQAItem
from v1.recommend.hybrid_rrf import hybrid_rrf_search, search_vector_catalog
from v1.recommend.query_rewrite import rewrite_query_from_activity
from v1.recommend.reranker import rerank_and_compress_candidates
from v1.recommend.schemas import UserActivityLog

EVAL_DATASET_PATH = Path("data/eval_golden_dataset.json")

# korean_products.json 실데이터와 100% 매칭되는 Golden QA 평가셋
DEFAULT_GOLDEN_QA: list[dict] = [
    {
        "question_id": "QA-001",
        "query_type": "exact_keyword",
        "question": "모델코드 16ZD90SP-KR0193 노트북의 정확한 무게, GPU, RAM 용량과 가격을 알려줘",
        "ground_truth": "LG전자 그램 프로 16 (모델코드 16ZD90SP-KR0193, 상품코드 SKU-0193-16ZD90SP)은 무게 1.19kg, 코어 울트라7, RTX4070 8GB, 64GB RAM, 512GB NVMe 스펙을 갖추고 있으며 가격은 1,500,000원이다.",
        "category": "노트북",
        "max_budget": 1800000,
        "activity_keywords": ["16ZD90SP-KR0193", "그램 프로 16 64GB"],
    },
    {
        "question_id": "QA-002",
        "query_type": "single_hop",
        "question": "50만원 이하 예산으로 맥북 연결 및 KVM 스위치, 피벗 스탠드가 지원되는 LG 27인치 4K 모니터 추천해줘",
        "ground_truth": "LG전자 울트라파인 4K UHD (모델코드 27UQ850V-KR0002, 가격 460,000원) 또는 27UQ850V-KR0058 (가격 350,000원) 모델이 27인치 4K IPS Black 패널과 피벗/엘리베이션 스탠드를 지원하여 적합하다.",
        "category": "모니터",
        "max_budget": 500000,
        "activity_keywords": ["27UQ850V-KR0002", "27인치 4K 피벗 모니터"],
    },
    {
        "question_id": "QA-003",
        "query_type": "multi_hop",
        "question": "노트북에 케이블 하나만 꽂아서 듀얼 모니터와 유선랜을 연결할 18포트 확장 칼디짓 TS4 도킹스테이션 추천해줘",
        "ground_truth": "칼디짓 TS4 썬더볼트4 독 라인업(예: TS4-US-AMZ-KR0032, TS4-US-AMZ-KR0064 등)은 18포트 확장, 썬더볼트4/USB4 40Gbps, 90W~98W PD 충전 및 듀얼 4K 60Hz 출력을 지원하여 케이블 하나로 모든 주변기기를 연결할 수 있다.",
        "category": "도킹스테이션",
        "max_budget": 450000,
        "activity_keywords": ["TS4-US-AMZ", "칼디짓 TS4 18포트"],
    },
    {
        "question_id": "QA-004",
        "query_type": "exact_keyword",
        "question": "모델코드 K8P-J3-KR-KR0003 키보드의 키 배열, 스위치 종류, 각인, 색상과 가격을 알려줘",
        "ground_truth": "키크론 K8 Pro 무선 텐키리스 (모델코드 K8P-J3-KR-KR0003)는 87키 텐키리스 배열, 저소음 팬터그래프 스위치, QMK/VIA 키매핑 지원, 한글 각인, 실버 그레이 색상이며 가격은 409,000원이다.",
        "category": "키보드",
        "max_budget": 450000,
        "activity_keywords": ["K8P-J3-KR-KR0003", "키크론 K8 Pro 저소음"],
    },
    {
        "question_id": "QA-005",
        "query_type": "exact_keyword",
        "question": "모델코드 SDSSDE81-2T00-KR0007 외장 SSD의 용량, 읽기 속도, 암호화 방식, 색상과 가격을 알려줘",
        "ground_truth": "샌디스크 익스트림 프로 V2 (모델코드 SDSSDE81-2T00-KR0007)는 4TB 용량, 읽기 2,000MB/s, AES 256비트 하드웨어 암호화, 단조 알루미늄 방열, 실버 색상이며 가격은 325,000원이다.",
        "category": "외장SSD",
        "max_budget": 400000,
        "activity_keywords": ["SDSSDE81-2T00-KR0007", "샌디스크 익스트림 프로 V2 4TB"],
    },
    {
        "question_id": "QA-006",
        "query_type": "single_hop",
        "question": "30만원 이하로 LDAC 코덱을 지원하는 소니 WF-1000XM5 노이즈캔슬링 이어폰 추천해줘",
        "ground_truth": "소니 WF-1000XM5 커널형 이어폰 중 LDAC/aptX Adaptive를 지원하는 30만원 이하 모델은 WF-1000XM5-KR0037 (259,000원, 블랙), WF-1000XM5-KR0981 (269,000원, 플래티넘 실버), WF-1000XM5-KR0005 (279,000원, 플래티넘 실버)이다.",
        "category": "오디오",
        "max_budget": 300000,
        "activity_keywords": ["WF-1000XM5", "소니 노이즈캔슬링 이어폰 LDAC"],
    },
    {
        "question_id": "QA-007",
        "query_type": "single_hop",
        "question": "10만원 이하로 사무실에서 쓸 무소음 스위치에 유무선 겸용 마우스 추천해줘",
        "ground_truth": "10만원 이하의 무소음 스위치·유무선 겸용 마우스는 로지텍 MX Vertical 버티컬 (모델코드 910-005447-KR0132, 59,000원, 4000 DPI, 57도 인체공학)과 로지텍 G Pro X 슈퍼라이트 2 (모델코드 910-006636-KR0060, 99,000원, 32000 DPI, 60g 초경량)이다.",
        "category": "마우스",
        "max_budget": 100000,
        "activity_keywords": ["무소음 마우스", "유무선 겸용 마우스"],
    },
    {
        "question_id": "QA-008",
        "query_type": "multi_hop",
        "question": "카페에서 펜으로 스케치할 큰 화면 태블릿이 필요한데, 셀룰러 말고 Wi-Fi 모델이고 512GB 저장공간에 16GB RAM인 갤럭시탭 S10 울트라를 95만원 이하로 추천해줘",
        "ground_truth": "갤럭시탭 S10 울트라 Wi-Fi 모델 중 14.6인치 AMOLED, 512GB, 16GB RAM 구성으로 95만원 이하인 제품은 SM-X920N-KR0142 (900,000원, 스페이스 블랙), SM-X920N-KR0998 (930,000원, 스페이스 블랙), SM-X920N-KR0654 (940,000원, 그라파이트)이다.",
        "category": "태블릿",
        "max_budget": 950000,
        "activity_keywords": ["SM-X920N", "갤럭시탭 S10 울트라 512GB"],
    },
    {
        "question_id": "QA-009",
        "query_type": "multi_hop",
        "question": "야외 촬영 데이터를 백업할 거라 IP65 방수방진이 되고 4TB에 하드웨어 암호화까지 지원하는 삼성 T7 Shield 외장 SSD를 20만원 이하로 추천해줘",
        "ground_truth": "삼성전자 포터블 SSD T7 Shield (모델코드 MU-PE2T0S-KR0031)는 IP65 방수방진, 4TB, 읽기 1,050MB/s, AES 256비트 하드웨어 암호화를 지원하는 블랙 모델로 가격은 125,000원이다.",
        "category": "외장SSD",
        "max_budget": 200000,
        "activity_keywords": ["MU-PE2T0S", "T7 Shield 4TB 암호화"],
    },
]

def load_or_create_golden_dataset() -> list[EvalQAItem]:
    """Golden QA 데이터셋 JSON 파일을 로드하거나 초기 생성합니다."""
    EVAL_DATASET_PATH.parent.mkdir(exist_ok=True)
    if not EVAL_DATASET_PATH.exists():
        EVAL_DATASET_PATH.write_text(
            json.dumps(DEFAULT_GOLDEN_QA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    raw_list = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    return [EvalQAItem(**item) for item in raw_list]

def collect_pipeline_outputs(pipeline_mode: str, top_k: int = 3) -> list[dict]:
    """평가셋의 각 질문을 지정된 파이프라인에 통과시켜 검색 문맥(contexts)과 생성 답변(answer)을 수집합니다."""
    qa_items = load_or_create_golden_dataset()
    collected: list[dict] = []
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(
        "아래 [상품 문맥]만 참고하여 질문에 답변하세요.\n\n[상품 문맥]\n{context}\n\n[질문]: {question}"
    )
    for item in qa_items:
        if pipeline_mode == "vector_only":
            # [Baseline] 활동 로그 변환 및 BM25 없이 순수 Vector 검색만 수행 (1,000개 중 파생 모델 구분 취약)
            vec_hits = search_vector_catalog(item.question, top_k=top_k)
            contexts = [doc.page_content for doc, _ in vec_hits]
            answer = (prompt | llm | StrOutputParser()).invoke({
                "context": "\n\n".join(contexts) if contexts else "검색 결과 없음",
                "question": item.question,
            })
        else:
            # [Improved] 활동 로그 Query Rewrite + BM25/Vector 하이브리드 RRF + 메타데이터 필터 + Re-ranking
            log = UserActivityLog(
                recent_searches=item.activity_keywords,
                clicked_products=[],
                preferred_category=item.category,
                max_budget=item.max_budget,
            )
            rewritten = rewrite_query_from_activity(item.question, log)
            candidates = hybrid_rrf_search(
                keyword_query=rewritten.keyword_query,
                semantic_query=rewritten.semantic_query,
                bm25_weight=0.6,
                vector_weight=0.4,
                top_k=top_k * 2,
                category=log.preferred_category,
                max_budget=log.max_budget,
            )
            reranked = rerank_and_compress_candidates(
                user_request=item.question,
                intent_summary=rewritten.intent_summary,
                hybrid_candidates=candidates,
                top_k=top_k,
            )
            reranked_id = [r["product_id"] for r in reranked]
            contexts = [c["document"].page_content for c in candidates if c["document"].metadata["product_id"] in reranked_id]
            answer = (prompt | llm | StrOutputParser()).invoke({
                "context": "\n\n".join(contexts) if contexts else "검색 결과 없음",
                "question": item.question,
            })

        collected.append({
            "question_id": item.question_id,
            "query_type": item.query_type,
            "question": item.question,
            "contexts": contexts if contexts else ["검색된 문맥 없음"],
            "answer": answer,
            "ground_truth": item.ground_truth,
        })

    return collected