"""Configuration for the Author Generation Prediction NLP system."""

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
LEXICON_DIR = DATA_DIR / "lexicon"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

# 5 Generation Classes (Required)
GENERATION_LABELS: List[str] = ["10대", "20대", "30대", "40대", "50대 이상"]
ID2GEN: Dict[int, str] = {i: label for i, label in enumerate(GENERATION_LABELS)}
GEN2ID: Dict[str, int] = {label: i for i, label in enumerate(GENERATION_LABELS)}
GENERATION_CENTER_AGES: List[float] = [15.5, 24.5, 34.5, 44.5, 58.0]
NUM_GENERATIONS: int = len(GENERATION_LABELS)

# 4 Document Types -> Clean (news, novel) vs Unrefined/Noisy (community, dialogue)
DOC_TYPE_LABELS: List[str] = ["news", "novel", "community", "dialogue"]
ID2DOCTYPE: Dict[int, str] = {i: label for i, label in enumerate(DOC_TYPE_LABELS)}
DOCTYPE2ID: Dict[str, int] = {label: i for i, label in enumerate(DOC_TYPE_LABELS)}
CLEAN_DOC_TYPES = {"news", "novel"}
NOISY_DOC_TYPES = {"community", "dialogue"}
NUM_DOC_TYPES: int = len(DOC_TYPE_LABELS)

# Hugging Face Hub Backbone Models (Exact User Specification)
MODEL_ID_TYPE: str = "klue/roberta-base"
MODEL_ID_CLEAN: str = "monologg/koelectra-base-v3-discriminator"
MODEL_ID_NOISY: str = "beomi/KcELECTRA-base-v2022"

# Data Source Metadata & Remote URLs
DATA_SOURCES = {
    "nikl_modu": {
        "name": "국립국어원 모두의 말뭉치 (신문/문학/메신저/웹)",
        "homepage": "https://corpus.korean.go.kr",
        "download_url": "https://kli.korean.go.kr/corpus/main/requestMain.do",
        "requires_auth": True,
    },
    "aihub_multisession": {
        "name": "AI Hub 한국어 멀티세션 대화 (dataSetSn=71678)",
        "homepage": "https://aihub.or.kr",
        "download_url": (
            "https://aihub.or.kr/aihubdata/data/view.do?"
            "srchOptnCnd=OPTNCND001&currMenu=115&topMenu=100"
            "&searchKeyword=%ED%95%9C%EA%B5%AD%EC%96%B4+%EB%A9%80%ED%8B%B0%EC%84%B8%EC%85%98+%EB%8C%80%ED%99%94"
            "&aihubDataSe=data&dataSetSn=71678"
        ),
        "dataset_sn": 71678,
        "requires_auth": True,
    },
    "hf_kor_unsmile": {
        "name": "Hugging Face smilegate-ai/kor_unsmile",
        "dataset_id": "smilegate-ai/kor_unsmile",
        "url": "https://huggingface.co/datasets/smilegate-ai/kor_unsmile",
        "requires_auth": False,
    },
    "github_everytime_dumul": {
        "name": "GitHub Dumul-KJH/everytime_ai",
        "repo_url": "https://github.com/Dumul-KJH/everytime_ai/tree/main",
        "raw_files": [
            "https://raw.githubusercontent.com/Dumul-KJH/everytime_ai/main/everytime_hotarticle.csv",
            "https://raw.githubusercontent.com/Dumul-KJH/everytime_ai/main/everytime_data.csv",
            "https://raw.githubusercontent.com/Dumul-KJH/everytime_ai/main/dataset_prepared_valid.jsonl",
        ],
        "requires_auth": False,
    },
    "github_everytime_joel": {
        "name": "GitHub joel-jo-querypie/evrytime-emotion-prediction",
        "repo_url": "https://github.com/joel-jo-querypie/evrytime-emotion-prediction",
        "raw_base": "https://raw.githubusercontent.com/joel-jo-querypie/evrytime-emotion-prediction/master/data/",
        "filenames": [
            "강대에타.csv",
            "건대에타.csv",
            "광운에타.csv",
            "숭실에타.csv",
            "한성에타.csv",
            "한신에타.csv",
        ],
        "requires_auth": False,
    },
    "hf_clean_supplement": {
        "name": "Hugging Face klue/klue (ynat clean news stream fallback)",
        "dataset_id": "klue/klue",
        "config_name": "ynat",
        "requires_auth": False,
    },
}

DEFAULT_MAX_LENGTH: int = 128
DEFAULT_YEAR: int = 2024
MIN_YEAR: int = 1980
MAX_YEAR: int = 2030
