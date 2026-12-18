"""B-04: Query Prefix와 정규화. GPU에 올라간 실제 모델을 재사용한다."""
from threading import Lock
from time import perf_counter
import math
from app.core.preflight import require_cuda
from app.services.errors import ServiceError

class E5:
    def __init__(self, settings):
        self.settings=settings
        self.model=None
        self.lock=Lock()
    def encode(self, query, meter):
        require_cuda()
        try:
            with self.lock:
                if self.model is None:
                    from sentence_transformers import SentenceTransformer
                    start=perf_counter()
                    self.model=SentenceTransformer(self.settings.embedding_model,device='cuda:0')
                    meter.record('embedding_model_load',start)
                if str(self.model.device) != 'cuda:0':
                    raise ServiceError('GPU_UNAVAILABLE')
                start=perf_counter()
                #!-----------------------------------------------------
                # [TODO 2번째 작성완료]
                #!-----------------------------------------------------
                vector = self.model.encode(
                    "query: " + query,
                    normalize_embeddings=True
                ).tolist()
                 #!-----------------------------------------------------
                meter.record('query_embedding',start)
                if len(vector)!=384 or not all(math.isfinite(x) for x in vector) or abs(sum(x*x for x in vector)-1)>0.01:
                    raise ServiceError('EMBEDDING_UNAVAILABLE','invalid_vector')
                return vector
        except ServiceError:
            raise
        except Exception as exc:
            raise ServiceError('EMBEDDING_UNAVAILABLE','gpu_oom' if type(exc).__name__=='OutOfMemoryError' else 'model_error') from None
#!---------------------------------------------------------------------------------------------------------------
# [작성에 사용한 프롬프트]
#!---------------------------------------------------------------------------------------------------------------
# `embeddings.py`의 E5 클래스 내부 `encode(self, query, meter)` 함수에서 TODO B-04 부분을 다음 요구사항에 맞게 구현해줘.

# **[입력]**
# - self: 환경 설정값과 Embedding 모델을 보관하는 E5 객체
# - query: 벡터로 변환할 검색 질문(문자열)
# - meter: 각 처리 단계의 소요 시간을 기록하는 객체

# **[처리]**
# 1. 입력받은 query 앞에 `query: ` 접두어를 붙인다.
# 2. E5 모델을 이용하여 해당 문자열을 벡터로 변환한다.
# 3. 벡터의 길이(크기)가 1이 되도록 정규화한다.
# 4. 생성된 ndarray(NumPy 배열)를 Python 리스트로 변환하고 vector 변수에 할당한다.

# **[활용할 기존 함수 및 속성]**
# - self.model.encode(): 문자열을 벡터로 변환하는 함수
# - normalize_embeddings=True: 벡터 정규화 옵션
# - tolist(): ndarray를 Python 리스트로 변환하는 함수

# **[출력]**
# - 384개의 실수로 구성된 정규화된 벡터(Python 리스트)
# - 생성된 리스트를 vector 변수에 할당하여 기존 검증 및 반환 코드에서 사용할 수 있도록 한다.

# **[구현 조건]**
# - TODO B-04 부분만 구현할 것.
# - 기존 모델 로딩, GPU 점검, 시간 측정, 벡터 검증 및 오류 처리 코드를 변경하지 않을 것.
# - 기존 함수명과 매개변수를 변경하지 않을 것.
# - 불필요한 함수나 라이브러리를 추가하지 않을 것.
#!---------------------------------------------------------------------------------------------------------------
# [개별테스트 실행결과: 정상작동]
#!---------------------------------------------------------------------------------------------------------------
# m:',sum(x*x for x in vector)**0.5); print(meter.summary())"
# W1127 14:15:10.335000 17516 Lib\site-packages\torch\distributed\elastic\multiprocessing\redirects.py:29] NOTE: Redirects are currently not supported in Windows or MacOs.
# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# Loading weights: 100%|█████████████████████████████████████████████| 199/199 [00:00<00:00, 2131.26it/s]
# Type: <class 'list'>
# Dimension: 384
# Norm: 0.9999999929217873
# {
#  'measurement': 'live_wall_clock', 
#  'tool_calls': 0, 
#  'model_calls': 0, 
#  'stages': [{'stage': 'embedding_model_load', 'latency_ms': 6631.201}, {'stage': 'query_embedding', 'latency_ms': 371.258}], 
#  'total_tokens_reported': None, 
#  'usage_observed_calls': 0, 
#  'usage_missing_calls': 0, 
#  'latency_ms': 27633.453
# }