# 세션 GRU 인코더 (Part C) — 런북

결정 요약: `docs/decisions.md` "세션 GRU 인코더". 결과·재현 정보: Part C 통합 보고서 C장.

## 무엇을 하나

- 계약은 `SessionEncoder`(`src/contracts/recommendation.py`)다. 입력 `clicks`는 FeatureStore `session_clicks`이고, 현재 세션의 view 상품 ID가 오래된 것부터 최신 순으로 들어 있다.
  - `encode(clicks)`는 GRU 마지막 은닉 상태(float32 64차원)를 돌려준다. 빈 세션이면 0 벡터를 돌려준다.
  - `interest(clicks)`는 다음 조회의 셀 중 확률이 가장 높은 것을 "대분류 / 소분류" 문자열로 돌려준다. 빈 세션이면 None이다. API `session_context.session_interest`에 들어간다.
- **모델:** 클릭마다 대분류·(대분류, 소분류) 셀·색상·가격 분위 임베딩(16차원 4개)을 이어 붙이고, 1층 `nn.GRU`(64)와 선형층으로 다음 조회 셀(343개)의 로짓을 낸다.
  - 상품 ID·persona·인기도는 쓰지 않는다. 카탈로그에 없는 ID는 버린다. 최근 20개(`max_len`)만 쓴다. 패딩은 `pack_padded_sequence`로 처리한다.
- **학습 목표:** 세션 접두(그 조회 직전 FeatureStore `session_clicks`)로 다음 view의 셀을 맞히는 교차 엔트로피다.
  - 접두는 C `HistoryFeatureUpdater`를 시간순으로 재생해 만든다. 그 조회와 그 이후 이벤트는 들어가지 않는다. 세션이 바뀌면 초기화된다.
- **서빙 연결:** `loader.load`가 `ModelSet`(D)으로 로드된다(session_gru → two_tower 순서).
  - 현재 `encode()`를 쓰는 소비자는 없다. 장기·단기 결합 방식은 decisions.md 미결이다.

## 실행

```bash
D=<A 데이터 폴더: meta.json, train.parquet, valid.parquet, products.parquet>
PYTHONHASHSEED=42 uv run python -m src.recommendation.session.train holdout --data-dir $D --out runs/h
PYTHONHASHSEED=42 uv run python -m src.recommendation.session.train final --data-dir $D --out runs/f \
    --epochs 10 --version 1 --models-dir models      # CURRENT는 쓰지 않는다
```

- 설정은 `configs/config.yaml`의 `session_gru` 섹션이다(공용 설정 제안, 승인 필요). seed는 `get_seed()`다.
- 실행 시간(CPU 4스레드): holdout 약 1.5분, final 약 2분.
- 활성화(승인 후): `models/session_gru/CURRENT`에 `v1`을 쓴다. D `ModelSet.refresh()`가 session_gru와 그에 의존하는 two_tower를 다시 로드한다.
