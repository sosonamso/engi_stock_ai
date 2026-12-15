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
- [일일 갱신](https://github.com/sosonamso/engi_stock_ai/actions/workflows/quant_v2_daily.yml)의 `DAILY_SOURCE`에서 실제 날짜와 공급원을 확인한다. `NH_NO_NEW_SESSION`이면 기존 거래일을 다시 쓰지 않는다.

## 수집 기준

한국시간 평일 18시 17분, 19시 17분, 21시 17분, 23시 17분과 05시 17분, 06시 17분, 07시 17분, 08시 17분, 10시 17분에 갱신을 시도한다. GitHub Actions의 시작 시각은 지연될 수 있다. 다음 거래일 08시 15분부터 전일 자료가 비면 오류로 처리한다. 정규장 시세만 조회하며 계좌 목록, 잔고, 주문에는 접근하지 않는다. [나무 공식 문서](https://www.nhplug.com/llms-full.txt)의 시세 요청만 사용한다. 종목별 일자별 시세와 기간별 요약을 확인하고, 같은 거래일의 상장주식수가 있을 때만 종가를 곱해 시가총액을 계산한다. 거래대금은 거래량과 고저가 범위로 단위를 확인할 수 있는 경우에만 환산한다. 공개 종목 목록에서 명시한 당일 거래정지에는 체결가를 채워 넣지 않는다.

비공개 원본에서 사용하던 품질·연속성 검사를 적용한다. 전일 종목의 시장별 99% 이상이 남아 있는지, 거래량과 가격 및 기준가가 유효한지 확인한다. KRX 서비스 제공 중에는 일봉 가격과 거래량을 비교한다. 유효 KRX 종목의 시가·고가·저가·종가 일치율이 99.9% 미만이거나 거래량 일치율이 98% 미만이면 KRX의 양쪽 시장을 함께 사용한다. 두 시장을 섞지 않는다. [KRX 공지](https://openapi.krx.co.kr/contents/OPP/MAIN/main/index.cmd)에 따라 예비 수집은 2027년 1월 29일까지만 시도한다. 두 경로 모두 불완전하면 최근 정상 결과를 보존한다.

매일 봉인된 데이터의 source.json에 출처를 기록한다. 임시 시세 파일은 실행기에서 지우고 공개 로그에 개별 시세를 남기지 않는다. 거래대금 단위가 검증되지 않거나 0이면 날짜가 일치하는 두 종가, 가격 범위, 거래량 및 기준가 검증을 통과한 경우에 한해 그 값만 결측으로 보관한다. NH_TURNOVER_UNVERIFIED로 건수를 확인할 수 있다. 기존 50개 지표는 종가와 거래량의 곱을 사용한다. 나무의 정규장 범위 및 거래대금 단위에 따라 기존 자료와 차이가 생길 수 있으므로 전환 초기에는 두 시장의 일치율을 확인한다.

시세 검증 실패 시 NH_VALIDATION에 응답 검증 사유별 첫 조회 건수만 남긴다. 거래정지 표시가 없는 누락 종목을 같은 속도 제한 아래 한 번 재조회한다. NH_RETRY의 unresolved는 재조회 후 남은 건수다. 불완전한 자료의 저장을 허용하지 않는다.

## 기준일 확인

[표본 진단](https://github.com/sosonamso/engi_stock_ai/actions/workflows/nh_freshness.yml)은 종가와 수급 최신일을 집계한다. 장중의 당일 행은 확정 종가로 간주하지 않는다. 정규장 일자별 시세는 currentDaily, 과거 기준가와 종가 대조는 period, 투자자별 현황은 currentInvestor를 사용한다. 표본 진단은 수급 연구 파일을 갱신하지 않는다. 원본은 NH_PLUG와 KRX_FALLBACK 중 하나만 사용하며 2027년 1월 29일 이후에는 KRX 보완 조회를 하지 않는다. 실제 갱신 여부는 PANEL과 FEATURES_CURRENT 또는 FACTOR_LAST 및 대시보드 기준일로 확인한다.
