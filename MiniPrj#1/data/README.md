# Data Directory (Zero-Local-Storage Streaming)

본 디렉터리는 대용량 원본 데이터셋을 로컬에 저장하지 않고 원격 스트림으로 불러오는 로더와 어휘 사전만 보관합니다.

## 데이터 출처별 스트리밍 방식

1. 국립국어원 모두의 말뭉치 (https://corpus.korean.go.kr)
   - 신청/다운로드: https://kli.korean.go.kr/corpus/main/requestMain.do
   - 대상: 신문 말뭉치, 문학(소설) 말뭉치, 메신저/웹 말뭉치
   - 인증이 필요한 데이터이므로 승인 후 획득한 URL 또는 아카이브 파일(`.zip`, `.tar.gz`)을 `--nikl_sources` 인자로 넘기면 압축을 풀지 않고 메모리 스트림으로 직접 읽습니다.

2. AI Hub 한국어 멀티세션 대화 (dataSetSn=71678)
   - 다운로드 안내: https://aihub.or.kr
   - 인증이 필요한 데이터이므로 승인 후 획득한 URL 또는 아카이브 파일을 `--aihub_sources` 인자로 넘기면 화자의 `age` / `age_group` 메타데이터를 5개 세대 라벨(0..4)로 자동 매핑하여 스트림 파싱합니다.

3. Hugging Face Datasets (`smilegate-ai/kor_unsmile`)
   - 링크: https://huggingface.co/datasets/smilegate-ai/kor_unsmile
   - `streaming=True` 옵션으로 로컬 디스크 저장 없이 실시간 스트리밍합니다.

4. GitHub 오픈소스 에브리타임 데이터셋
   - `Dumul-KJH/everytime_ai` (https://github.com/Dumul-KJH/everytime_ai/tree/main)
   - `joel-jo-querypie/evrytime-emotion-prediction` (https://github.com/joel-jo-querypie/evrytime-emotion-prediction)
   - HTTPS Raw URL을 `requests.get(..., stream=True)`로 메모리 내에서 직접 파싱합니다.
