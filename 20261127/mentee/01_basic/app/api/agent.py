"""B-12: FastAPI는 요청을 받고 서비스 결과를 반환한다."""
from uuid import uuid4
from fastapi import APIRouter,Request
from app.schemas.agent import AskRequest,AskResponse
from app.services.metrics import Meter
from app.services.errors import ServiceError

router=APIRouter(prefix='/api/v1')
@router.post('/agent/ask',response_model=AskResponse)
def ask(body:AskRequest,request:Request):
    runtime=request.app.state.get_runtime()
    runtime.health()
    request_id=str(uuid4());meter=Meter(runtime.settings)
#!----------------------------------------------------------
# [TODO 11번째 구현완료]
#!----------------------------------------------------------
    return runtime.agent.ask(request_id, body, meter)
#!----------------------------------------------------------
# [작성에 사용된 프롬프트]
#!----------------------------------------------------------
### B-12. FastAPI와 AI Agent 연결

# **대상 파일:** `app/api/agent.py`

# ### 1. 입력
# - request_id
# - body
# - meter

# ### 2. 처리
# - 기존 runtime의 Agent에 입력값을 전달하여 사용자 요청을 처리한다.

# ### 3. 출력
# - Agent의 처리 결과를 반환한다.

# ### 4. 구현 조건
# - 기존 runtime.agent.ask()를 활용한다.
# - AskResponse 응답 규칙을 준수한다.
# - TODO B-12 영역만 구현한다.
#!----------------------------------------------------------