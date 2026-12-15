# EngiStock 나무 PLUG 일일 시세

## 등록

1. [GitHub 저장소 환경 설정](https://github.com/sosonamso/engi_stock_ai/settings/environments)에서 `nh-quotes`를 연다. 없다면 **New environment**를 누르고 이름을 입력한 뒤 **Configure environment**를 선택한다.
2. **Deployment branches and tags**에서 **Selected branches and tags**를 선택하고 **Add deployment branch or tag rule**에서 **Branch**와 `main`을 등록한다. 매번 승인하는 보호 규칙이 있으면 예약 작업도 승인 전까지 대기한다.
3. **Environment secrets** 아래의 **Add environment secret**에서 다음 두 항목을 각각 입력해 **Add secret**으로 저장한다.

| Name | Secret에 붙여 넣을 값 |
|---|---|
| `NHPLUG_APP_KEY` | 나무 PLUG의 APP KEY |
| `NHPLUG_APP_SECRET` | 나무 PLUG의 APP Secret |

기존 `KRX_TOKEN`은 과거 자료와 학습 결과의 복호화에 계속 사용한다. 나무 키를 저장소 파일, Variables, 공개 실행 입력란, 커밋, 이슈, 채팅에 적지 않는다. 기존 화면용 개인 키 파일도 바꾸지 않는다. 환경에 대한 접근 권한을 가진 워크플로를 변경할 수 있는 사람은 키를 사용할 수도 있다. 기본 브랜치의 쓰기 권한을 제한한다.

## 연결 확인

[나무 시세 연결 점검](https://github.com/sosonamso/engi_stock_ai/actions/workflows/nh_plug_check.yml)에서 **Run workflow**를 눌러 main에서 한 번 실행한다. 키가 등록되면 토큰 발급에 따른 보안 알림이 올 수 있다. 토큰은 한 실행 안에서만 재사용한다. 동일한 시각에 별도 점검과 정기 수집을 함께 실행하지 않는다.

- `NH_MASTER`는 공개 종목 목록의 시장별 건수다. 인증 성공을 의미하지 않는다.
- `NH_SETUP_PENDING`은 키 중 하나 이상이 연결되지 않은 상태다. `NH_AUTH_OK`는 인증 성공, `NH_PROBE_OK`는 두 시장 표본의 일자별·기간별 응답 확인을 뜻한다.
- [일일 갱신](https://github.com/sosonamso/engi_stock_ai/actions/workflows/quant_v2_daily.yml)은 나무 PLUG로 일봉과 수급을 함께 조회한다. KRX는 요청의 시장 구분이다. 운영 워크플로에서 KRX 통계 API 예비 조회를 끄고 기존 KRX_TOKEN은 보관소 암호화에 사용한다.

## 수집과 검증

한국시간 평일 오후 6시 이후에는 당일, 그 전에는 직전 거래일을 목표로 한다. 휴장일과 주말은 건너뛴다. 2027년 이후 거래일은 closed.txt 및 posting.py 달력을 갱신해야 한다. 예약 시각은 평일 18시 17분, 19시 17분, 21시 17분, 23시 17분과 05시 17분, 06시 17분, 07시 17분, 08시 17분, 10시 17분이다. GitHub Actions는 예약보다 늦게 시작되거나 실행이 생략될 수 있다.

1. 2026년 12월 14일부터 일봉과 수급의 공통 날짜를 관리한다. 미완료 거래일이 여러 날이면 오래된 날짜부터 한 회에 하루씩 처리한다. 이미 검증한 날짜는 암호화 보관소에서 복원한다.
2. 나무의 국내주식 종목 파일에서 기존 코스피·코스닥 대상 목록을 읽는다. 시세 조회에만 접근한다. 정규장 일봉은 currentDaily의 거래일을 지정해 선택하고 period의 기준가와 종가를 대조한다. 고가·저가, 등락률, 거래량, 상장주식수 기준일을 검사한다. 거래대금의 단위를 확정할 수 없으면 별도 표시하고 원화 거래대금을 비운다. 기존 50개 지표용 거래대금 대용치는 종가와 거래량의 곱이다.
3. currentInvestor에서 bsop_date1이 일치하는 거래량·외국인·기관·프로그램 수급을 추출한다. 수급 응답 거래량과 정규장 거래량을 각각 보존한다. 2026년 12월 14일 표본에서 수급 거래량은 시간외 거래를 포함한 전체장 거래량과 일치했다. 수급 응답의 현재가는 정규장 종가로 사용하지 않는다. 무거래 종목은 원본에 남기고 분석용 CSV에서 제외한다. 결측 수급을 순매수 0으로 바꾸지 않는다.
4. 전 종목에 유효한 일봉이 있고 체결 종목의 수급이 확보돼야 검증본을 만든다. 미완료 자료는 암호화한 뒤 다음 실행에서 실패 종목만 재조회한다. 유효 종목 수 급감과 거래 연속성도 검사한다. 누락 또는 검증 오류가 남아 있으면 당일 종목 선정으로 넘어가지 않는다.
5. 기존 과거 연구 자료와 동결된 일봉은 그대로 보존한다. 일별 수급 파일은 장기 연구용 입력과 분리한다. 투자 후보 선정은 기존 B 규칙을 유지한다.

## 저장 및 장애 확인

- 원본은 비공개 초안의 암호화 파일로 저장한다. 검증본의 라벨은 `namuh_daily_v1_YYYYMMDD`이고 미완료 및 전수 점검용은 `namuh_pair_v1_YYYYMMDD`이다. 전수 점검 단독 성공은 운영 완료를 의미하지 않는다.
- `Draft.read`로 복원한 검증본에는 시세·수급 원본을 정규화한 `pair.json`, 거래가 있는 종목의 `flow.csv`, 집계 `coverage.json`이 있다. CSV의 종목코드는 앞자리 0을 유지한다. 날짜와 종목코드를 함께 사용해 일봉과 연결한다.
- PAIR_PLAN은 목표일과 현재 처리일, PAIR_SUMMARY는 시장별 모집단과 오류 집계, PAIR_VERIFIED는 검증본 저장 또는 복원을 보여준다. PAIR_CURRENT는 일봉과 수급이 목표일까지 이어졌음을 의미한다. 이어서 FACTOR_LAST 또는 FEATURES_CURRENT와 B_PUBLISHED 또는 B_CURRENT의 날짜까지 확인한다.
- 실패 시 [일일 갱신](https://github.com/sosonamso/engi_stock_ai/actions/workflows/quant_v2_daily.yml)을 재실행한다. PAIR_RETRY는 재조회 대상 수다. 마감 전의 당일 값과 과거 일자의 종목 정보가 섞이지 않도록 거래일을 고정한다. [날짜별 표본 점검](https://github.com/sosonamso/engi_stock_ai/actions/workflows/nh_freshness.yml)은 별도 읽기 전용 작업이다.
