#----------------------------------------------------------------
#! [preflist.py]: 일반적으로 실행 전 필요한 환경 갖췄는지 확인하는 파일
#----------------------------------------------------------------
from app.services.errors import ServiceError

#---------------------------------------------------------------------
#! [require_cuda()] NVIDIA GPU를 CUDA를 통해 사용할 수 있는지 확인하는 함수
#---------------------------------------------------------------------
def require_cuda():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise ServiceError('GPU_UNAVAILABLE')
    return 'cuda:0'

#---------------------------------------------------------------------
#! [preflight()] 여러 점검을 종합적으로 수행하는 함수
#---------------------------------------------------------------------
def preflight(settings, repo):
    # 1. DB 점검
    result = repo.preflight()

    # 2. CUDA 점검
    gpu = require_cuda()

    # 3. 유효 벡터 점검
    if result.get("eligible_vectors", 0) == 0:
        raise ServiceError("EMBEDDING_UNAVAILABLE")

    # 4. LLM 설정 점검
    if not settings.llm_configured:
        raise ServiceError("LLM_UNAVAILABLE")

    # 5. 점검 결과에 GPU 및 모델 설정 정보 추가
    result.update({
        "gpu": gpu,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "llm": "configured",
    })

    return result

#---------------------------------------------------------------------
#! [preflight()] 작성에 사용된 프롬프트
#---------------------------------------------------------------------
# `preflight.py`의 `preflight(settings, repo)` 함수를 다음 요구사항에 맞게 구현해줘.

# **[입력]**
# - settings: 환경 설정값(.env)을 담은 Settings 객체
# - repo: DB 접근 및 작업 기능을 제공하는 Repository 객체
#   (settings의 DB 주소 + 계정 및 비밀번호 > db 객체로 저장 > 그 db를 통해 조회, 등록, 수정, 점검 등 필요한 작업 할 수 있도록 구성한 것이 repo)

# **[처리]**
# 1. DB 점검 결과를 가져온다.
# 2. CUDA 점검 결과를 가져온다.
# 3. 유효 벡터가 0개이면 ServiceError('EMBEDDING_UNAVAILABLE')를 발생시킨다.
# 4. API 키 또는 LLM 모델명이 설정되지 않았다면 ServiceError('LLM_UNAVAILABLE')를 발생시킨다.
# 5. 모든 점검을 통과하면 DB 점검 결과에 GPU 및 모델 설정 정보를 추가한다.

# **[활용할 기존 함수 및 속성]**
# - repo.preflight(): DB 점검 결과를 딕셔너리로 반환
# - require_cuda(): 정상일 경우 'cuda:0' 반환
# - DB 점검 결과의 eligible_vectors: 유효 벡터 개수
# - settings.llm_configured: API 키와 LLM 모델명 설정 여부(bool)
# - settings.embedding_model: Embedding 모델명
# - settings.reranker_model: Reranker 모델명

# **[출력]**
# 기존 DB 점검 결과에 다음 항목을 추가한 딕셔너리를 반환한다.
# - gpu: CUDA 점검 결과
# - embedding_model: Embedding 모델명
# - reranker_model: Reranker 모델명
# - llm: 'configured'

# **[구현 조건]**
# - 기존 함수와 속성을 최대한 활용할 것.
# - 기존 DB 점검 결과의 항목을 유지할 것.
# - 기존 함수의 이름과 입력값을 변경하지 않을 것.
# - 기존 TODO B-02 부분만 구현할 것.
# - 불필요한 함수나 라이브러리를 추가하지 않을 것.

#---------------------------------------------------------------------
#! [preflight()] 실행결과: 정상작동
#---------------------------------------------------------------------
# {
#   "db": "ready",
#   "database": "report_agent_lab",
#   "pgvector": "0.8.7",
#   "categories": [
#     "DAILY_WORK",
#     "DATA_PROCESSING",
#     "EXPERIMENT",
#     "MEETING",
#     "PROMPT",
#     "RESEARCH_PLAN"
#   ],
#   "eligible_vectors": 180,
#   "gpu": "cuda:0",
#   "embedding_model": "intfloat/multilingual-e5-small",
#   "reranker_model": "BAAI/bge-reranker-v2-m3",
#   "llm": "configured"
# }