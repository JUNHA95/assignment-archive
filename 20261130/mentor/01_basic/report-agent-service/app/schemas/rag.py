from typing import Annotated, Literal
from pydantic import StringConstraints
from app.schemas.agent import Contract, Category, Source

# Direct RAG에서는 원 질문을 검색 질문으로 사용한다.
RagQuestion = Annotated[str, StringConstraints(
    strict=True, strip_whitespace=True, min_length=5, max_length=300
)]
#!_________________________________________________________________________________
class RagAskRequest(Contract):
    # 사용자의 질문(question)이 지켜야 할 입력 조건을 지정한다.
    # RagQuestion은 문자열 양쪽의 공백을 제거하고, 질문의 길이를 5~300자로 제한하는 타입이다.
    # ① "  보고서 63번을 알려줘.  " → 양쪽 공백 제거 후 검증 통과
    # ② "안녕" → 5자 미만이므로 검증 실패(HTTP 422)
    # ③ 300자를 초과하는 질문 → 검증 실패(HTTP 422)
    question: RagQuestion
    category_code: Category | None = None
#!_________________________________________________________________________________

class RagAskResponse(Contract):
    request_id: str
    status: Literal['completed', 'insufficient_evidence']
    answer: str
    sources: list[Source]
    latency_ms: float
