"""B-07: 동일 후보의 순위만 CUDA Cross-Encoder로 변경한다."""
import math
from threading import Lock
from time import perf_counter
from app.core.preflight import require_cuda
from app.services.errors import ServiceError

class Reranker:
    def __init__(self,settings):
        self.settings=settings;self.model=None;self.lock=Lock()
    def rank(self,query,docs,meter):
        if not docs:
            return []
        require_cuda()
        try:
            with self.lock:
                if self.model is None:
                    from sentence_transformers import CrossEncoder
                    start=perf_counter()
                    self.model=CrossEncoder(self.settings.reranker_model,device='cuda:0',max_length=self.settings.rerank_max_length)
                    meter.record('reranker_model_load',start)
                if str(self.model.model.device)!='cuda:0':
                    raise ServiceError('GPU_UNAVAILABLE')
                start=perf_counter()
                #!---------------------------------------------------
                # [TODO 5번째 구현완료]
                #!---------------------------------------------------
                pairs = [
                    (query, doc.metadata['title'] + ' ' + doc.metadata['overview'])
                    for doc in docs
                ]

                scores = self.model.predict(
                    pairs,
                    batch_size=self.settings.rerank_batch_size,
                    show_progress_bar=False
                )

                ranked = sorted(
                    zip(docs, scores),
                    key=lambda x: (
                        -float(x[1]),
                        x[0].metadata['report_id']
                    )
                )
                #!---------------------------------------------------
                meter.record('cross_encoder_rerank',start)
                if len(ranked)!=len(docs) or any(not math.isfinite(float(s)) for _,s in ranked):
                    raise ServiceError('RERANKER_UNAVAILABLE','invalid_score')
                return [d.model_copy(update={'metadata':{**d.metadata,'reranker_score':float(s)}}) for d,s in ranked]
        except ServiceError:
            raise
        except Exception as exc:
            raise ServiceError('RERANKER_UNAVAILABLE','gpu_oom' if type(exc).__name__=='OutOfMemoryError' else 'model_error') from None
#!----------------------------------------------
# [작성에 사용한 프롬프트]
#!----------------------------------------------
# ## B-07. rank() 구현

# **대상 파일:** `app/rag/reranker.py`

#* 1. 입력
# - `query`: 검색 질문
# - `docs`: 검색된 Document 객체 목록
# - `meter`: 실행 시간 측정 객체

#* 2. 처리
# 1. 각 Document의 metadata에서 `title`과 `overview`를 가져와 공백으로 연결한다.
# 2. `(query, 제목 + 개요)` 형태의 쌍 목록을 생성한다.
# 3. `self.model.predict()`를 호출하여 각 쌍의 관련성 점수를 계산하고 `scores`에 할당한다.
#    - `batch_size=self.settings.rerank_batch_size`
#    - `show_progress_bar=False`
# 4. `zip()`을 사용하여 `docs`와 `scores`를 연결한다.
# 5. 관련성 점수 내림차순으로 정렬한다.
#    - 점수가 같으면 `report_id` 오름차순으로 정렬한다.
# 6. 정렬된 결과를 `ranked`에 할당한다.

#* 3. 활용할 기존 함수 및 속성
# - `self.model.predict()`: 관련성 점수 계산
# - `self.settings.rerank_batch_size`: 한 번에 처리할 쌍의 개수
# - `doc.metadata['title']`: 보고서 제목
# - `doc.metadata['overview']`: 보고서 개요
# - `doc.metadata['report_id']`: 보고서 ID
# - `zip()`: Document와 점수 연결
# - `sorted()`: 정렬

#* 4. 출력
# - `ranked`: `(Document, 관련성 점수)` 형태의 튜플을 담은 리스트
# - 최종 반환은 기존 코드에서 처리한다.

#* 5. 구현 조건
# - 기존 검색 후보를 추가하거나 제거하지 않고 순서만 변경한다.
# - 보고서 제목과 개요 사이에는 공백을 넣는다.
# - 기존 모델 로딩, 시간 측정, 검증 및 반환 코드는 유지한다.
# - TODO B-07 영역만 구현하고 나머지 코드는 수정하지 않는다.
#!----------------------------------------------
# [실행 결과: 정상 작동]
#!----------------------------------------------
# Count: 2
# [(101, '실험 보고서', 0.6112597584724426), (102, '회의록', 1.637055174796842e-05)]
# {
# 'measurement': 'live_wall_clock', 
# 'tool_calls': 0, 
# 'model_calls': 0, 
# 'stages': [{'stage': 'reranker_model_load', 'latency_ms': 5480.757}, {'stage': 'cross_encoder_rerank', 'latency_ms': 252.133}], 
# 'total_tokens_reported': None, 
# 'usage_observed_calls': 0, 
# 'usage_missing_calls': 0, 
# 'latency_ms': 10866.933
# }
#!----------------------------------------------