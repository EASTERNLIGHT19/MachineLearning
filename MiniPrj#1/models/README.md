# Models Directory

본 디렉터리는 3개의 Hugging Face 사전학습 모델과 세대 추측 확장 모듈을 구현합니다.

## 아키텍처 구성

1. `TextTypeClassifier` (`klue/roberta-base`)
   - `[CLS]`와 `AttentionPooler` 출력을 결합하여 `news`, `novel`, `community`, `dialogue` 4개 문서 유형을 분류하고 정제 텍스트 확률(`clean_prob = P(news) + P(novel)`)을 계산합니다.

2. `GenerationFusionClassifier` (`monologg/koelectra-base-v3-discriminator` & `beomi/KcELECTRA-base-v2022`)
   - 텍스트 인코딩: 백본 `[CLS]` + 토큰별 어텐션 가중치를 반환하는 `AttentionPooler`
   - 생성 연도 인코딩: 정규화 및 주기(sin/cos) 연도 특징 벡터 -> 32차원 MLP
   - 텍스트 유형 인코딩: 1단계 모델이 추정한 4차원 문서 유형 확률 -> 32차원 MLP
   - Feature Fusion Head: `[text_vec ; year_emb ; type_emb]` -> LayerNorm + GELU MLP -> 5개 세대(`10대`, `20대`, `30대`, `40대`, `50대 이상`) 로짓 출력

3. `LexicalTemporalScorer` (`scoring.py`)
   - 기능 1: 연도별 유행어 탐지 및 코호트 추정 나이(`core_age_at_peak + (text_year - peak_year)`) 반영
   - 기능 2: 세대별 특징 어휘 및 문체 패턴 가중치 부여
   - 기능 3: `common_words.txt` 공통 어휘 제외 및 공통어 비율에 따른 어휘 가중치 감쇄
   - 기능 5: 문서 유형별 세대 사전 연관성(`DOMAIN_AGE_PRIOR`) 반영
