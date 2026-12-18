"""B-05/I-03: 검색 질문과 원래 질문은 구별한다. 명시 ID는 정확히 제한."""

import re
from time import perf_counter
from app.rag.documents import to_document
from app.rag.ids import explicit_ids


class Retriever:
    def __init__(self, repo, embedder):
        self.repo = repo          # DB에서 관련 보고서를 검색하는 객체
        self.embedder = embedder  # 질문을 벡터로 변환하는 E5 객체

    def search(self, query, category_code, top_k, meter, exact_ids=None):

        # --------------------------------------------------
        # [1단계] 검색 대상 확인
        # --------------------------------------------------
        # ① exact_ids가 None인 경우: 질문에서 보고서 ID를 추출
        #    예: "63번 보고서의 안전 문제를 알려줘" → [63]
        #
        # ② exact_ids가 전달된 경우: 전달받은 ID를 사용
        #    검색 질문이 수정되더라도 원래 지정한 보고서 ID를 유지
        #
        # ③ 지정된 ID가 없는 경우: 일반적인 의미 검색 수행

        ids = sorted(explicit_ids(query) if exact_ids is None else exact_ids)


        # --------------------------------------------------
        # [2단계] 사용자 검색 질문을 벡터로 변환 (Embedding)
        # --------------------------------------------------
        # 입력: 검색 질문(query)
        # 처리: E5 모델을 이용하여 문장의 의미를 숫자로 변환
        # 출력: 384차원의 벡터
        #
        # DB에 미리 저장된 보고서 벡터와 비교하기 위한 과정
        # 실제 E5는 CUDA GPU, query 접두어, 벡터 정규화를 사용

        # BEGIN D31-B04-01
        vector = self.embedder.encode(query, meter)
        # END D31-B04-01


        # --------------------------------------------------
        # [3단계] PostgreSQL에서 관련 보고서 검색
        # --------------------------------------------------
        start = perf_counter()
        rows = []

        # ① 보고서 ID가 지정된 경우
        #    예: ids = [63, 75]
        #    → 63번과 75번 보고서로 검색 대상을 제한
        #    → 해당 보고서가 없더라도 다른 보고서로 대체하지 않음
        #
        # ② 보고서 ID가 지정되지 않은 경우
        #    예: ids = []
        #    → [None]을 사용하여 ID 제한 없이 의미 검색 수행

        for rid in ids or [None]:

            # 입력
            # - vector: 질문 벡터
            # - category_code: 검색할 카테고리
            # - top_k: 검색할 최대 보고서 수
            # - rid: 검색할 보고서 ID (None이면 ID 제한 없음)
            #
            # 처리
            # - Repository를 통해 PostgreSQL에 검색 요청
            # - pgvector로 질문 벡터와 보고서 벡터의 거리 비교
            #
            # 출력
            # - 관련성이 높은 보고서 데이터
            # - 검색 결과를 rows에 누적

            # BEGIN D31-B04-02
            rows.extend(
                self.repo.candidates(vector, category_code, top_k, rid)
            )
            # END D31-B04-02

        # DB 검색에 소요된 시간 기록
        meter.record('pgvector_retrieval', start)


        # --------------------------------------------------
        # [4단계] 검색 결과 정리 및 반환
        # --------------------------------------------------
        # ① 벡터 거리가 가까운 순서대로 정렬
        #    거리가 같다면 보고서 ID가 작은 순서대로 정렬
        #
        # ② 상위 top_k개의 보고서만 선택
        #
        # ③ DB에서 가져온 데이터를 LangChain의 Document 형식으로 변환
        #    - page_content: 보고서 본문
        #    - metadata: 보고서 ID, 제목, 거리 등의 부가 정보
        #
        # ④ 변환된 Document 목록 반환

        return [
            to_document(r)
            for r in sorted(
                rows, key=lambda r: (r['distance'], r['report_id'])
            )[:top_k]
        ]