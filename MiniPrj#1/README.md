# 작성자 세대 추측 NLP 모델 (Author Generation Prediction NLP)

한글 텍스트와 생성 연도를 입력받아 작성자의 세대를 **10대, 20대, 30대, 40대, 50대 이상**의 5개 범주로 분류하는 3단계 트랜스포머 파이프라인입니다.
데이터셋을 로컬 저장소에 저장하지 않고 Hugging Face Streaming API 및 GitHub HTTPS 스트림(및 인가된 아카이브 스트림)으로 메모리(RAM)에 직접 불러와 학습하도록 설계했습니다.

## 1. 프로젝트 구조

```text
generation_nlp/
├── .gitignore
├── README.md
├── requirements.txt
├── config.py                      # 5개 세대 라벨, 4개 문서 유형, HF 모델 ID, 데이터 출처 정의
├── train.py                       # 무저장 스트리밍 기반 3모델 순차 학습 스크립트
├── main.py                        # 추론 CLI / 데모 / 대화형 실행 스크립트
├── data/
│   ├── README.md                  # 4개 데이터 출처 및 스트리밍 로딩 안내
│   ├── streaming_loader.py        # 로컬 무저장 스트리밍 로더 & PyTorch IterableDataset
│   ├── weak_labeler.py            # 자기보고식 정규표현식(누수 방지 마스킹) + 약지도 라벨러
│   └── lexicon/
│       ├── common_words.txt       # 대중적 공통 어휘 목록 (기능 3)
│       ├── age_keywords.json      # 세대별 특징 어휘 및 문체 패턴 사전 (기능 2)
│       └── year_keywords.json     # 시대/연도별 유행어 및 코호트 기준 나이 사전 (기능 1)
└── models/
    ├── README.md                  # 3모델 아키텍처 및 Feature Fusion 설계 문서
    ├── generation_models.py       # TextTypeClassifier(RoBERTa) & GenerationFusionClassifier(Ko/KcELECTRA)
    ├── scoring.py                 # 연도 코호트 / 세대 어휘 / 공통어 제외 / 도메인-세대 사전확률 모듈
    ├── pipeline.py                # 통합 추론 파이프라인 (유형 판별 -> 조건부 분기 -> 가중치 보정)
    └── checkpoints/               # [Git 제외] 학습 완료 가중치 및 metrics JSON
```

## 2. 사용 오픈소스 NLP 모델 (Hugging Face Hub)

1. `klue/roberta-base` (1단계: 텍스트 유형 판별기)
   - 뉴스/소설(정제 텍스트)과 커뮤니티/대화(비정제 텍스트)를 분류하여 2단계 분석 모델로 분기합니다.
2. `monologg/koelectra-base-v3-discriminator` (2-A단계: 정제 텍스트 세대 분류기)
   - 뉴스 기사, 소설 등 정제된 문장에서 Attention Pooling + 생성 연도 인코더 + 텍스트 유형 인코더를 결합하여 5개 세대를 예측합니다.
3. `beomi/KcELECTRA-base-v2022` (2-B단계: 비정제 텍스트 세대 분류기)
   - 커뮤니티, 댓글, 메신저 대화 등 신조어/은어/구어체가 포함된 텍스트에서 Attention Pooling + 연도/유형 Feature Fusion으로 5개 세대를 예측합니다.

## 3. 데이터 출처 및 로컬 무저장 스트리밍 방식

- (1) 국립국어원 모두의 말뭉치 (`https://kli.korean.go.kr/corpus/main/requestMain.do`)
  - 신문/문학/메신저/웹 말뭉치: 승인 후 확보한 원격 URL 또는 `.zip`/`.tar.gz` 경로를 `--nikl_sources`로 전달하면 압축 해제 없이 메모리 스트림으로 직접 파싱합니다.
- (2) AI Hub 한국어 멀티세션 대화 (`dataSetSn=71678`, `https://aihub.or.kr`)
  - 승인 후 확보한 원격 URL 또는 `.zip`/`.tar.gz` 경로를 `--aihub_sources`로 전달하면 압축 해제 없이 화자 연령 메타데이터와 발화를 스트림 파싱합니다.
- (3) Hugging Face Datasets (`smilegate-ai/kor_unsmile`)
  - `datasets.load_dataset(..., streaming=True)`로 디스크 저장 없이 실시간 스트리밍합니다.
- (4) GitHub (`Dumul-KJH/everytime_ai`, `joel-jo-querypie/evrytime-emotion-prediction`)
  - `requests.get(..., stream=True)`로 원격 CSV/JSONL을 메모리에서 직접 파싱합니다.

## 4. 실행 방법

### 환경 설치
```bash
py -3.12 -m pip install -r requirements.txt
```

### 학습 실행 (로컬 데이터셋 저장 없음)
```bash
# 공개 스트리밍 소스만으로 즉시 학습 (Hugging Face + GitHub 스트리밍)
py -3.12 train.py --epochs 3 --batch_size 16 --max_per_source 250 --unfreeze_last_n 1

# 국립국어원 및 AI Hub 인가 아카이브/URL을 함께 스트리밍 학습할 때
py -3.12 train.py --nikl_sources /path/or/url/nikl_news.zip /path/or/url/nikl_messenger.zip \
                 --aihub_sources /path/or/url/aihub_71678.zip \
                 --epochs 5 --unfreeze_last_n -1
```

### 추론 및 데모 실행
```bash
# 5세대 + 시대별 코호트 데모 실행
py -3.12 main.py --demo

# 단일 텍스트 추론
py -3.12 main.py --text "이번 연봉협상 동결이라 이직 준비 중인데 신혼집 전세대출 이자가 부담이네요" --year 2024

# 대화형 실행
py -3.12 main.py --interactive
```
