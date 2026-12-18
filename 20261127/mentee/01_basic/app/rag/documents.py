"""B-06: 실제 VIEW 원문을 LangChain Document와 Metadata로 보존."""
from langchain_core.documents import Document
from app.services.errors import ServiceError

def to_document(row):
    #!----------------------------------------------
    # [TODO 4번째 구현 완료]
    #!----------------------------------------------
    source_id = f"RPT-{row['report_id']}"

    return Document(
        page_content=row['content'],
        metadata={
            'source_id': source_id,
            'report_id': row['report_id'],
            'title': row['title'],
            'category_code': row['category_code'],
            'revision': row['revision'],
            'overview': row['overview'],
            'distance': row['distance']
        }
    )
    #!----------------------------------------------

def source_of(doc):
    return {k:doc.metadata[k] for k in ('source_id','report_id','title','category_code','revision')}

#!----------------------------------------------
# [작성에 사용한 프롬프트]
#!----------------------------------------------
# ## B-06. to_document() 구현

# **대상 파일:** `app/rag/documents.py`

#* 1. 입력
# - `row`: B-05에서 검색한 보고서 한 건의 정보(dict)

#* 2. 처리
# 1. `row['content']`를 Document의 `page_content`에 할당한다.
# 2. `row['report_id']`를 이용하여 `source_id`를 생성한다.
#    - 예: report_id가 101이면 `RPT-101`
# 3. 다음 정보를 `metadata`에 할당한다.
#    - `source_id`: 생성한 출처 ID
#    - `report_id`: 보고서 ID
#    - `title`: 보고서 제목
#    - `category_code`: 카테고리 코드
#    - `revision`: 수정 버전
#    - `overview`: 보고서 개요
#    - `distance`: 코사인 거리

#* 3. 활용할 기존 함수 및 속성
# - `Document()`: LangChain의 문서 객체 생성
# - `page_content`: 문서 본문 저장
# - `metadata`: 문서의 부가 정보 저장

#* 4. 출력
# - 생성된 Document 객체 1개

#* 5. 구현 조건
# - 입력받은 보고서 정보를 임의로 변경하지 않는다.
# - TODO B-06 영역만 구현하고 나머지 코드는 수정하지 않는다.
#!----------------------------------------------
# [실행 결과: 정상작동]
#!----------------------------------------------
# Type: <class 'langchain_core.documents.base.Document'>
# page_content: 실험 결과를 기록했습니다.
# metadata: {
#       'source_id': 'RPT-101', 
#       'report_id': 101, 
#       'title': '실험 보고서', 
#       'category_code': 'EXPERIMENT', 
#       'revision': 1, 
#       'overview': '실험 결과 정리', 
#       'distance': 0.15
# }
#!----------------------------------------------