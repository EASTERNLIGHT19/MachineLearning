"""CLI and demo runner for the 3-Model Author Generation Prediction NLP system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from config import CHECKPOINT_DIR, DEFAULT_YEAR
from models.pipeline import AuthorGenerationPipeline

DEMO_EXAMPLES: List[Tuple[str, int, str]] = [
    (
        "오늘 급식 마라탕 나와서 개꿀이었음 수행평가 때문에 억까 당할 뻔했는데 완전 럭키비키잖아 ㅋㅋㅋ",
        2024,
        "10대 (비정제 커뮤니티)",
    ),
    (
        "1교시 전공 교수님 과제 폭탄이라 에타 난리 났음 종강하고 취준 자소서 쓰면서 인턴 지원해야지",
        2024,
        "20대 (비정제 에브리타임 스타일)",
    ),
    (
        "이번 연봉협상 동결이라 이직 준비 중인데 신혼집 전세대출 이자랑 아기 어린이집 비용 때문에 맞벌이도 빠듯하네요",
        2024,
        "30대 (비정제 커뮤니티)",
    ),
    (
        "방가방가 옛날 하이텔 PC통신 쓰던 시절 생각나네요 큰애 학군지 사교육비랑 건강검진 결과 보면서 노후 준비 고민 중입니다",
        2024,
        "40대 (시대 어휘 + 40대 특징)",
    ),
    (
        "정년퇴직 후 산악회 동창들과 둘레길 다녀왔습니다^^ 며느리가 손주 데리고 와서 정말 행복했네요... 늘 건강하세요~~",
        2024,
        "50대 이상 (비정제 구어체/문체)",
    ),
    (
        "수도권 주택 청약 경쟁률이 급등하면서 신혼부부와 30대 실수요자의 주거 부담 완화 대책이 요구되고 있다.",
        2024,
        "정제 텍스트 (뉴스 기사 -> KoELECTRA 라우팅)",
    ),
    (
        "하이루 방가방가 오늘 야자 끝나고 싸이월드 도토리 충전해서 미니홈피 꾸밀 사람 킹왕짱 재밌겠다",
        2006,
        "2006년 작성 텍스트 (동일 표현의 시대별 코호트 비교 -> 10대)",
    ),
]


def format_prediction(res: Dict) -> str:
    tt = res["text_type_analysis"]
    lex = res["lexical_temporal_analysis"]
    lines = [
        "-" * 72,
        f"입력 텍스트 : {res['input_text']}",
        f"생성 연도   : {res['input_year']}",
        f"예측 세대   : {res['predicted_generation']} (신뢰도: {res['confidence'] * 100:.1f}%)"
        + (" [공통어 비중 높음 - 판별 유보 권장]" if res.get("is_ambiguous_common_text") else ""),
        "세대별 확률 : " + " | ".join(f"{k}: {v * 100:.1f}%" for k, v in res["generation_probabilities"].items()),
        f"텍스트 유형 : {tt['predicted_type']} ({'정제 텍스트' if tt['is_clean_text'] else '비정제 텍스트'}, 정제확률 {tt['clean_probability'] * 100:.1f}%)",
        f"분기 모델   : {res['routed_backbone_model']}",
    ]

    if res["transformer_top_attended_tokens"]:
        toks = ", ".join(f"{t['token']}({t['attention']:.2f})" for t in res["transformer_top_attended_tokens"])
        lines.append(f"주요 어텐션 : {toks}")

    if lex["year_evidence"]:
        yr_str = ", ".join(
            f"{e['expression']}(유행:{e['peak_year']}년 -> 추정나이 {e['estimated_writer_age']}세/{e['inferred_generation']})"
            for e in lex["year_evidence"]
        )
        lines.append(f"연도 특징어 : {yr_str}")

    if lex["age_evidence"]:
        age_str = "; ".join(f"{gen}: {', '.join(words[:5])}" for gen, words in lex["age_evidence"].items())
        lines.append(f"세대 특징어 : {age_str}")

    if lex["excluded_common_words"]:
        lines.append(
            f"제외 공통어 : {', '.join(lex['excluded_common_words'][:8])} "
            f"(공통어 비율: {lex['common_ratio'] * 100:.1f}%, 가중치 감쇄계수: {lex['common_attenuation']:.2f})"
        )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Author Generation Prediction NLP Inference CLI")
    parser.add_argument("--text", type=str, default=None, help="Korean text to analyze.")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Creation year of the text.")
    parser.add_argument("--routing", choices=["hard", "soft"], default="hard", help="Routing mode between KoELECTRA and KcELECTRA.")
    parser.add_argument("--lexical_weight", type=float, default=0.85, help="Weight for lexical/temporal adjustment logits.")
    parser.add_argument("--checkpoint_dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-generation & multi-era demo suite.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive REPL mode.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON format.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = AuthorGenerationPipeline(
        checkpoint_dir=args.checkpoint_dir,
        lexical_weight=args.lexical_weight,
    )

    if args.demo or (args.text is None and not args.interactive):
        results = []
        for text, year, desc in DEMO_EXAMPLES:
            res = pipeline.predict(text=text, year=year, routing_mode=args.routing)
            results.append(res)
            if not args.json:
                print(f"\n[테스트 케이스: {desc}]")
                print(format_prediction(res))
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if args.interactive:
        print("작성자 세대 추측 NLP 대화형 모드 (종료하려면 q 입력)")
        while True:
            text = input("\n텍스트 입력 > ").strip()
            if text.lower() in {"q", "quit", "exit"}:
                break
            if not text:
                continue
            raw_year = input(f"텍스트 생성 연도 입력 (기본값 {DEFAULT_YEAR}) > ").strip()
            year = int(raw_year) if raw_year.isdigit() else DEFAULT_YEAR
            res = pipeline.predict(text=text, year=year, routing_mode=args.routing)
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                print(format_prediction(res))
        return

    res = pipeline.predict(text=args.text, year=args.year, routing_mode=args.routing)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_prediction(res))


if __name__ == "__main__":
    main()
