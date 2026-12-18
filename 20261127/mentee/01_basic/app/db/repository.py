"""B-03/B-05/B-10: 고정 SELECT와 bind parameter만 사용. SQL을 모델에 노출하지 않는다."""
from sqlalchemy import text
from app.services.errors import ServiceError
from app.core.settings import MODEL

CATEGORIES = {'EXPERIMENT','DAILY_WORK','RESEARCH_PLAN','DATA_PROCESSING','PROMPT','MEETING'}
# PostgreSQL 내장 sha256(bytea): 기존 UTF-8 SHA-256과 동일. 신규 extension 불필요.
FRESH = """r.index_status = 'ready' AND e.model_name = :model
AND e.indexed_revision = r.revision AND public.vector_dims(e.embedding) = 384
AND public.vector_norm(e.embedding) > 0
AND e.overview_hash = encode(sha256(convert_to(r.overview,'UTF8')),'hex')"""
JOIN = """FROM public.reports r JOIN public.report_embeddings e ON e.report_id=r.report_id
JOIN public.report_read_view v ON v.report_id=r.report_id"""
TABLES = ('report_categories','reports','report_embeddings','experiment_reports',
          'daily_work_reports','research_plans','data_processing_reports','prompt_reports','prompt_versions','meeting_minutes')

class Repository:
    def __init__(self, db):
        self.db = db
    def preflight(self):
        with self.db.read() as conn:
            db = conn.execute(text('SELECT current_database()')).scalar_one()
            extension = conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar_one_or_none()
            codes = set(conn.execute(text('SELECT code FROM public.report_categories')).scalars())
            if db != 'report_agent_lab' or not extension or codes != CATEGORIES:
                raise ServiceError('DB_UNAVAILABLE')
            count = conn.execute(text('SELECT count(*) '+JOIN+' WHERE '+FRESH),{'model':MODEL}).scalar_one()
            return {'db':'ready','database':db,'pgvector':extension,'categories':sorted(codes),'eligible_vectors':count}
    def candidates(self, vector, category_code, top_k, report_id=None):
        #!---------------------------------------------------------------
        # [TODO 3번째 구현완료]
        #!---------------------------------------------------------------
        with self.db.read() as conn:
            rows = conn.execute(
                text(
                    'SELECT '
                    'v.report_id, '
                    'v.title, '
                    'v.category_code, '
                    'v.content, '
                    'v.revision, '
                    'v.overview, '
                    'e.embedding OPERATOR(public.<=>) CAST(:vec AS vector) AS distance '
                    + JOIN +
                    ' WHERE ' + FRESH +
                    ' AND (CAST(:cat AS text) IS NULL OR v.category_code=:cat)'
                    ' AND (CAST(:rid AS bigint) IS NULL OR v.report_id=:rid)'
                    ' ORDER BY distance ASC, v.report_id ASC'
                    ' LIMIT :k'
                ),
                {
                    'vec': str(vector),
                    'cat': category_code,
                    'rid': report_id,
                    'k': top_k,
                    'model': MODEL
                }
            ).mappings()

            return [dict(row) for row in rows]
    #!---------------------------------------------------------------
    # [TODO 8번째 구현완료]
    #!---------------------------------------------------------------
    def lookup(self, report_id):
        with self.db.read() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT
                        r.report_id,
                        c.code AS category_code,
                        r.index_status,
                        r.revision,
                        COALESCE(
                            (""" + FRESH + """),
                            false
                        ) AS embedding_fresh
                    FROM public.reports r
                    JOIN public.report_categories c
                        ON c.category_id = r.category_id
                    LEFT JOIN public.report_embeddings e
                        ON e.report_id = r.report_id
                        AND e.model_name = :model
                    WHERE r.report_id=:rid
                    """
                ),
                {
                    'rid': report_id,
                    'model': MODEL
                }
            ).mappings().first()

            if row is None:
                return {
                    'status': 'not_found',
                    'report_id': report_id
                }

            return {
                'status': 'found',
                'report_id': row['report_id'],
                'category_code': row['category_code'],
                'index_status': row['index_status'],
                'revision': row['revision'],
                'embedding_fresh': row['embedding_fresh']
            }
    #!---------------------------------------------------------------
    def snapshot(self):
        # 고정된 테이블 목록만 사용. 내용/비밀번호를 출력하지 않고 row count와 digest만 저장.
        with self.db.read() as conn:
            conn.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ'))
            result = {}
            for table in TABLES:
                sql = text("SELECT count(*) AS count, encode(sha256(convert_to(COALESCE(string_agg(j, E'\\n' ORDER BY j),''),'UTF8')),'hex') AS sha256 "
                           f'FROM (SELECT row_to_json(t)::text AS j FROM public.{table} t) s')
                result[table] = dict(conn.execute(sql).mappings().one())
            return result

#!---------------------------------------------------------------
# [TODO 3 작성에 사용한 프롬프트]
#!---------------------------------------------------------------
# ## B-05. candidates() 구현

# **대상 파일:** `app/db/repository.py`

#* 1. 입력
# - `vector`: 검색 질문을 변환한 384차원 벡터(list)
# - `category_code`: 검색 대상 카테고리
# - `top_k`: 반환할 최대 보고서 개수
# - `report_id`: 특정 보고서 ID(기본값 None)

#* 2. 처리
# 1. 데이터베이스에 연결한다.
# 2. SELECT에 다음 필드를 포함한다.
#    - `v.report_id`, `v.title`, `v.category_code`, `v.content`, `v.revision`, `v.overview`
#    - `e.embedding <=> CAST(:vec AS vector) AS distance`
# 3. 기존 `JOIN`과 `FRESH`를 활용하여 최신 상태의 정상적인 보고서 벡터만 검색 대상으로 설정한다.
# 4. 입력값에 따라 검색 범위를 제한한다.
#    - `category_code`가 None이면 전체 카테고리, 아니면 해당 카테고리만 검색한다.
#    - `report_id`가 None이면 ID 제한 없이 검색하고, 아니면 해당 ID의 보고서만 검색한다.
# 5. `distance` 오름차순으로 정렬하고, 거리가 같으면 `report_id` 오름차순으로 정렬한다.
# 6. 상위 `top_k`개의 검색 결과를 가져온다.

#* 3. 활용할 기존 함수 및 속성
# - `self.db.read()`: 데이터베이스 연결
# - `conn.execute()`: SQL 실행
# - `text()`: SQL문 작성 및 바인딩 변수 사용
# - `JOIN`: 보고서, 보고서 벡터, VIEW 연결 조건
# - `FRESH`: 검색 대상 벡터의 최신성 및 유효성 조건
# - `MODEL`: Embedding 모델명

#* 4. 출력
# - 검색된 보고서 정보를 담은 `list[dict]`
# - 각 딕셔너리는 `report_id`, `title`, `category_code`, `content`, `revision`, `overview`, `distance`를 포함한다.
# - 검색 결과가 없으면 빈 리스트를 반환한다.

#* 5. 구현 조건
# - `:vec`, `:cat`, `:rid`, `:k`, `:model` 바인딩 변수를 사용한다.
# - 입력받은 벡터를 PostgreSQL의 vector 자료형으로 변환할 수 있는 형식으로 전달한다.
# - 사용자 입력값을 SQL 문자열에 직접 삽입하지 않는다.
# - 기존 `JOIN`, `FRESH`, `MODEL`을 수정하지 않는다.
# - TODO B-05 영역만 구현하고 나머지 코드는 수정하지 않는다.

#!---------------------------------------------------------------
# [TODO 8 작성에 사용한 프롬프트]
#!---------------------------------------------------------------
# ## B-10. lookup() 구현

# **대상 파일:** `app/db/repository.py`

#* 1. 입력
# - `report_id`: 조회할 보고서 ID

#* 2. 처리
# - 보고서 ID를 기준으로 보고서의 존재 여부와 현재 상태를 조회한다.
# - 저장된 벡터가 최신 상태인지 검사한다.
# - 벡터가 없거나 최신 상태가 아니더라도 보고서 자체가 존재하면 조회할 수 있도록 한다.

#* 3. 출력
# - 보고서가 존재하면 `found`와 보고서 상태 정보를 반환한다.
# - 보고서가 존재하지 않으면 `not_found`를 반환한다.

#* 4. 구현 조건
# - 기존 FRESH 조건을 활용한다.
# - 사용자 입력값은 SQL 바인딩 방식으로 전달한다.
# - 기존 TODO 요구사항과 프로젝트의 반환 규칙을 준수한다.
# - TODO B-10 영역만 구현한다.
#!---------------------------------------------------------------
# [TODO 10에서의 오류 발생 및 해결]
#! --------------------------------------------------------------
# 1. 발생한 오류
# - DB_UNAVAILABLE: 보고서 상태를 조회하는 과정에서 오류 발생
# - preflight 실행 결과, DB 연결 자체에는 문제가 없었음.
#
# 2. 오류 원인 및 수정 사항
# (1) 잘못된 JOIN 조건
# - 수정 전: c.code = r.category_code
# - 수정 후: c.category_id = r.category_id
# - pgAdmin에서 실제 테이블 구조를 확인한 결과,
#   reports 테이블에는 category_code가 존재하지 않았음.
# - 두 테이블의 공통 컬럼인 category_id를 이용하도록 수정함.
#
# (2) 반환값 누락
# - category_code가 조회 및 반환 항목에서 누락되어 있었음.
# - SELECT문과 반환 딕셔너리에 category_code를 추가함.
#
# (3) 반환 필드명 불일치
# - 수정 전: is_fresh
# - 수정 후: embedding_fresh
# - 기존 프로젝트의 반환 규칙에 맞게 필드명을 수정함.
#
# 3. 테스트 결과
# - 존재하는 보고서: found 및 보고서 상태 정보 정상 반환
# - 존재하지 않는 보고서: not_found 정상 반환
# - 벡터가 최신 상태가 아닌 경우와 반환 스키마는 아직 미검증
#
# 4. 핵심 교훈
# - AI가 실제 DB에 접근할 수 없다면 테이블명과 컬럼명을
#   직접 확인하여 프롬프트에 제공해야 함.
# - 반환값의 필드명과 형식은 기존 프로젝트의 규칙과 일치해야 함.
# ------------------------------------------------------------