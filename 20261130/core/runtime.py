from app.core.settings import load_settings
from app.db.connection import Database
from app.db.repository import Repository
from app.rag.embeddings import E5
from app.rag.retriever import Retriever
from app.rag.reranker import Reranker
from app.rag.pipeline import RagPipeline
from app.core.models import make_model
from app.services.rag_service import RagService
from app.core.preflight import preflight
from app.agent import AgentService


# Runtime: RAG와 Agent를 실행하는 데 필요한 구성요소를 준비하고,
# 서로 연결하여 관리하는 역할을 한다.
class Runtime:

    def __init__(self, settings=None, repo=None, embedder=None,
                 reranker=None, model_factory=None):

        # --------------------------------------------------
        # [1단계] 실행에 필요한 구성요소 준비
        # --------------------------------------------------

        # ① 환경설정 준비(DB 주소, 모델명, 검색할 문서 수 등)
        # - 외부에서 settings를 전달받으면 해당 설정을 사용한다.
        # - 전달받지 않으면 load_settings()로 기본 설정을 불러온다.
        self.settings = settings or load_settings()

        # ② DB 연결 및 조회 기능 준비
        # - repo가 있으면 전달받은 Repository를 그대로 사용한다.
        #   예: 테스트용 Repository를 전달하여 실제 DB 없이 테스트한다.
        # - repo가 없으면 실제 DB 연결을 관리할 Database 객체와
        #   데이터를 조회할 Repository 객체를 생성한다.
        self.db = None if repo is not None else Database(self.settings)
        self.repo = repo if repo is not None else Repository(self.db)

        # ③ Embedding 및 Reranker 객체 준비
        # - 외부에서 객체를 전달받으면 해당 객체를 사용한다.
        # - 전달받지 않으면 환경설정을 바탕으로 기본 객체를 생성한다.
        # E5: 사용자의 질문을 숫자 벡터로 변환한다.
        # Reranker: 검색된 문서를 질문과 관련성이 높은 순서로 재정렬한다.
        self.embedder = embedder if embedder is not None else E5(self.settings)
        self.reranker = reranker if reranker is not None else Reranker(self.settings)

        # ④ LLM 생성 함수 준비
        # - model_factory가 있으면 전달받은 함수를 사용한다.
        # - 없으면 환경설정에 맞는 LLM을 생성하는 함수를 준비한다.
        # 지금 LLM을 호출하는 것이 아니라, 나중에 필요할 때
        # LLM 객체를 생성할 수 있도록 함수를 저장해 놓는 것이다.
        self.model_factory = model_factory or (lambda: make_model(self.settings))


        # --------------------------------------------------
        # [2단계] RAG Pipeline 조립
        # --------------------------------------------------

        # 앞에서 준비한 구성요소들을 연결하여 RAG 처리 과정에 전달한다.
        # ① Retriever: Embedding과 Repository를 이용해 관련 문서를 검색
        # ② Reranker: 검색된 문서를 관련성이 높은 순서로 재정렬
        # ③ Model Factory: 답변 생성에 필요한 LLM을 준비
        #
        # 예: "시설 안전 관련 보고서를 알려줘."
        # 질문 벡터 변환 → DB 문서 검색 → 재정렬
        # → Context 구성 → LLM 답변 생성
        #
        # 현재는 위 과정을 실제로 실행하는 것이 아니라,
        # 나중에 질문이 들어오면 실행할 수 있도록 Pipeline을 조립한다.
        self.pipeline = RagPipeline(
            self.settings, Retriever(self.repo, self.embedder),
            self.reranker, self.model_factory,
        )


        # --------------------------------------------------
        # [3단계] RAG 및 Agent Service 생성
        # --------------------------------------------------

        # ① RAG Service 생성
        #! BEGIN D31-B03-01
        # 조립한 RAG Pipeline을 실제 서비스에서 사용할 수 있도록 전달한다.
        # Direct RAG와 Agent가 각각 별도의 RAG Pipeline을 만들지 않고,
        # 동일한 RagService를 공유하도록 구성한다.
        self.rag_service = RagService(self.settings, self.pipeline)
        #! END D31-B03-01

        # ② Agent Service 생성
        # Agent가 사용할 환경설정, DB 조회 기능, RAG 기능,
        # LLM 생성 함수를 전달한다.
        #
        # 예: 사용자 질문에 따라 다음과 같은 기능을 사용할 수 있다.
        # - "보고서의 핵심 내용을 알려줘." → RAG 검색 기능 사용
        # - "63번 보고서의 인덱싱 상태를 알려줘." → DB 조회 기능 사용
        # - 두 가지를 모두 요청하면 두 기능을 함께 사용할 수 있다.
        #
        # 여기서는 Agent Service 객체만 준비하며,
        # 실제 Agent는 사용자 요청을 처리할 때 구성한다.
        self.agent = AgentService(
            self.settings, self.repo,
            self.rag_service, self.model_factory
        )


    # --------------------------------------------------
    # [4단계] 실행 환경 준비 상태 점검
    # --------------------------------------------------

    def health(self):
        #! BEGIN D31-B03-02
        # RAG와 Agent를 실행하기 위한 환경이 준비되었는지 확인한다.
        # 예: DB 연결 상태, 벡터 데이터, CUDA 사용 가능 여부,
        #     LLM 관련 환경설정 등을 점검한다.
        #
        # 실제 질문을 처리하거나 모델을 로드하는 과정은 아니므로
        # 유료 LLM API 호출도 발생하지 않는다.
        return preflight(self.settings, self.repo)
        #! END D31-B03-02


    # --------------------------------------------------
    # [5단계] 사용한 자원 정리
    # --------------------------------------------------

    def close(self):
        # 서비스 종료 시 Runtime이 직접 생성한 DB 연결 자원을 정리한다.
        # ① self.db가 있는 경우: DB 연결 자원을 정리한다.
        # ② self.db가 없는 경우: 외부에서 Repository를 전달받았으므로
        #    Runtime에서 직접 정리하지 않는다.
        if self.db:
            self.db.close()