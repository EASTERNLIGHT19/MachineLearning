"""Comprehensive evaluation suite for the 3-Model Author Generation Prediction Pipeline.

Evaluates:
1. Held-out Unseen Multi-Generation & Multi-Genre Benchmark (all 5 generations, clean + noisy)
2. Real Remote Streamed Validation Slice (Everytime 20대, KLUE News clean routing, Kor_Unsmile noisy routing)
3. Temporal Cohort Consistency Tests (same era slang in 2006 vs 2024)
4. Common-Word Neutrality Tests (Feature 3: age-agnostic text should have low confidence / high entropy)
5. Ablation Study: Neural-Only vs Hard Hybrid vs Soft Hybrid
6. Expected Calibration Error (ECE), 5x5 Confusion Matrix, Per-class F1, and Latency
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from config import CHECKPOINT_DIR, CLEAN_DOC_TYPES, DOC_TYPE_LABELS, GEN2ID, GENERATION_LABELS
from data.streaming_loader import (
    stream_github_everytime_dumul,
    stream_hf_clean_news_supplement,
    stream_hf_kor_unsmile,
)
from models.pipeline import AuthorGenerationPipeline

# Completely UNSEEN evaluation benchmark (zero overlap with training/calibration seeds)
# Format: (text, year, expected_doc_type, expected_is_clean, expected_gen_label)
UNSEEN_BENCHMARK: List[Tuple[str, int, str, int, int]] = [
    # --- 10대 (0) ---
    ("시험 끝나고 애들이랑 노래방 갔다가 마라탕 먹고 인생네컷 찍음 오늘 텐션 ㄹㅇ 레전드 ㅋㅋㅋ", 2024, "community", 0, 0),
    ("담임 쌤이 야자 빠지면 부모님께 전화한다고 해서 학원 숙제만 겨우 끝냈다 수행평가 너무 많음", 2024, "community", 0, 0),
    ("고2 모의고사 국어 시간 부족해서 3지문 찍었는데 등급컷 떨어졌으면 좋겠다 제발 ㅠㅠ", 2024, "community", 0, 0),
    ("너 그 유튜버 신곡 들었어? 진짜 폼 미쳤다 오늘 급식도 맛있어서 완전 럭키비키야", 2024, "dialogue", 0, 0),
    ("어쩔티비 저쩔티비 아 교복 치마 줄였다가 아침 등교길에 쌤한테 걸려서 킹받네", 2023, "dialogue", 0, 0),
    ("방학식 끝나자마자 학원 특강 들으러 가야 하는데 개학 전에 내신 문제집 다 풀 수 있을까", 2024, "dialogue", 0, 0),
    ("전국 중고등학교 학생들은 새 학기를 맞아 수행평가 비중 확대에 따른 학습 전략을 고민하고 있다.", 2024, "news", 1, 0),
    ("교문 앞 분식집에서 떡볶이를 나누어 먹던 아이들은 다가오는 기말고사와 반배정 이야기를 꺼냈다.", 2023, "novel", 1, 0),
    # --- 20대 (1) ---
    ("1교시 전공 교수님 과제 폭탄이라 에타 난리 났음 종강하고 취준 자소서 쓰면서 인턴 지원해야지", 2024, "community", 0, 1),
    ("수강신청 망해서 공강 하나도 없이 연강 잡혔다 학식 먹고 과방 가서 팀플 자료 정리해야 함", 2024, "community", 0, 1),
    ("휴학하고 토익 오픽 따면서 대외활동 두 개 병행 중인데 취뽀하기 진짜 힘드네", 2024, "community", 0, 1),
    ("전역하고 복학했는데 후배들이랑 세대차이 느껴짐 그래도 동아리 엠티는 재밌더라", 2024, "dialogue", 0, 1),
    ("자취방 보증금 모으려고 주말마다 카페 알바 뛰면서 졸업논문 쓰고 있어 완전 번아웃 온 듯", 2024, "dialogue", 0, 1),
    ("신입사원 면접 최종 합격해서 드디어 취준 탈출했다 첫 월급 받으면 친구들한테 밥 살게", 2024, "dialogue", 0, 1),
    ("대학생과 사회 초년생을 중심으로 인턴십과 취업 준비 비용 부담이 해마다 증가하는 추세다.", 2024, "news", 1, 1),
    ("도서관 열람실 스탠드 불빛 아래에서 그는 낡은 전공 서적과 이력서 초안을 번갈아 훑어보았다.", 2023, "novel", 1, 1),
    # --- 30대 (2) ---
    ("연봉협상 끝나고 이직 알아보는 중인데 경력직 면접 보려고 연차 쓰기가 눈치 보이네요", 2024, "community", 0, 2),
    ("신혼부부 특공 청약 또 떨어져서 전세대출 연장하기로 했어요 맞벌이해도 내집마련이 쉽지 않네요", 2024, "community", 0, 2),
    ("아기 산후조리원 나오자마자 새벽 수유에 기저귀 갈아주느라 정신없어요 육아휴직 연장 고민 중입니다", 2024, "community", 0, 2),
    ("주말에 상견례 마치고 스드메 투어 다녀왔어 축의금 장부 정리하고 혼수 가전 보러 가야 해", 2024, "dialogue", 0, 2),
    ("팀장님이 갑자기 야근 지시해서 어린이집 하원 시간에 와이프 혼자 갔네요 미안해서 죽겠어요", 2024, "dialogue", 0, 2),
    ("과장 달고 성과급 조금 올랐는데 주담대 이자랑 카시트 분유 값 나가면 남는 게 없어요", 2024, "dialogue", 0, 2),
    ("수도권 신혼부부 주거 지원과 육아휴직 급여 현실화가 30대 맞벌이 가구의 핵심 현안으로 떠올랐다.", 2024, "news", 1, 2),
    ("야근을 마치고 돌아온 아파트 현관 앞에서 그는 유모차 바퀴의 빗물을 닦으며 깊은 숨을 내쉬었다.", 2023, "novel", 1, 2),
    # --- 40대 (3) ---
    ("큰애가 중학생 올라가더니 학군지 사교육비랑 학비가 무섭게 들어가네요 집사람과 고민이 큽니다", 2024, "community", 0, 3),
    ("부장 진급 이후 업무 압박이 심한데 명퇴 이야기도 돌아서 퇴직금과 노후 설계를 다시 점검 중입니다", 2024, "community", 0, 3),
    ("재건축 단지 종부세랑 양도세 계산해보니 부동산 세금 부담이 만만치 않아 관망하기로 했습니다", 2024, "community", 0, 3),
    ("건강검진 내시경 결과 혈압이랑 당뇨 주의 나와서 이번 주말 라운딩 취소하고 등산 가기로 했어요", 2024, "dialogue", 0, 3),
    ("노안 때문에 작은 글씨가 안 보여서 돋보기 맞췄네요 패밀리카 몰고 애들 캠핑 데려가면 허리디스크가 뻐근합니다", 2024, "dialogue", 0, 3),
    ("라떼는 하이텔 천리안 PC통신으로 채팅하던 시절이었는데 요즘 후배들이랑 세대차이가 확 나네요", 2024, "dialogue", 0, 3),
    ("중년 직장인의 고용 안정성과 자녀 사교육비 경감 대책이 가계 재무 건전성의 핵심 변수로 지목된다.", 2024, "news", 1, 3),
    ("학부모 상담을 마치고 교정을 나서던 그는 노안이 찾아온 눈을 비비며 은퇴 이후의 삶을 떠올렸다.", 2023, "novel", 1, 3),
    # --- 50대 이상 (4) ---
    ("정년퇴직 앞두고 국민연금 예상 수령액 조회해 봤습니다^^ 노후자금 아껴서 귀촌 준비할까 합니다~~", 2024, "community", 0, 4),
    ("주말 산악회 회원들과 둘레길 완주하고 막걸리 한잔 했습니다... 역시 건강이 최고입니다^^", 2024, "community", 0, 4),
    ("임플란트 시술에 백내장 검사까지 마쳤더니 관절염 무릎이 쑤시네요... 다들 환절기 건강하세요~~", 2024, "community", 0, 4),
    ("며느리가 손주 데리고 놀러 와서 하루 종일 웃음꽃이 피었습니다^^ 좋은 하루 되세요~~", 2024, "dialogue", 0, 4),
    ("환갑 기념 동창회 계모임 다녀왔습니다... 젊은 시절 추억 나누니 옛날 생각나고 참 좋더군요^^", 2024, "dialogue", 0, 4),
    ("자식농사 다 마치고 사위랑 손녀 보는 재미로 전원주택 텃밭 가꾸며 지냅니다 평안하시길 축복합니다", 2024, "dialogue", 0, 4),
    ("초고령 사회 진입을 앞두고 정년 연장과 기초연금 및 국민연금 개편 논의가 국회에서 본격화되었다.", 2024, "news", 1, 4),
    ("칠순을 넘긴 노인은 마당 한켠의 텃밭에 물을 주며 젊은 시절을 함께 보낸 벗들의 얼굴을 떠올렸다.", 2023, "novel", 1, 4),
]

# Temporal cohort shift pairs: SAME or equivalent 2000s slang at 2006 vs 2024
COHORT_SHIFT_PAIRS: List[Tuple[str, int, int, Tuple[int, ...], Tuple[int, ...]]] = [
    # (text, early_year, late_year, expected_early_gens, expected_late_gens)
    ("하이루 방가방가 싸이월드 도토리 선물 고마워 일촌평 남겼어 킹왕짱", 2006, 2024, (0, 1), (2, 3)),
    ("안습이네 지못미 미니홈피 배경음악 바꾸고 도토리 충전해야겠다", 2007, 2024, (0, 1), (2, 3)),
    ("하이텔 천리안 나우누리 PC통신 동호회 정모 나갔다가 삐삐 연락 받았다", 1996, 2024, (0, 1), (3, 4)),
]

# Common-word-only neutral sentences (Feature 3: should NOT claim 99% certainty!)
NEUTRAL_COMMON_SENTENCES: List[Tuple[str, int]] = [
    ("안녕하세요 오늘 날씨가 정말 좋아요 친구와 카페에서 커피를 마셨습니다", 2024),
    ("나무 아래에서 하늘을 보며 밥과 물을 먹고 집으로 갔습니다 감사합니다", 2024),
    ("어제와 내일 시간이 있으면 우리 가족과 함께 음식과 영화를 보고 싶습니다", 2024),
]


def compute_ece(probs_list: List[np.ndarray], labels: List[int], n_bins: int = 10) -> float:
    """Expected Calibration Error across confidence bins."""
    confs = np.array([float(np.max(p)) for p in probs_list])
    preds = np.array([int(np.argmax(p)) for p in probs_list])
    correct = (preds == np.array(labels)).astype(np.float32)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))
    return ece


def _entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(len(p)))  # Normalized [0, 1]


def evaluate_mode(
    pipeline: AuthorGenerationPipeline,
    routing_mode: str,
    lexical_weight: float,
) -> Dict:
    y_true, y_pred = [], []
    clean_true, clean_pred = [], []
    type_true, type_pred = [], []
    probs_list: List[np.ndarray] = []
    latencies_ms: List[float] = []
    errors: List[Dict] = []

    for text, year, exp_type, exp_clean, exp_gen in UNSEEN_BENCHMARK:
        t0 = time.perf_counter()
        res = pipeline.predict(text=text, year=year, routing_mode=routing_mode, lexical_weight=lexical_weight)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        pred_gen = GEN2ID[res["predicted_generation"]]
        probs = np.array([res["generation_probabilities"][g] for g in GENERATION_LABELS], dtype=np.float32)

        y_true.append(exp_gen)
        y_pred.append(pred_gen)
        probs_list.append(probs)

        tt = res["text_type_analysis"]
        clean_true.append(exp_clean)
        clean_pred.append(1 if tt["is_clean_text"] else 0)
        type_true.append(exp_type)
        type_pred.append(tt["predicted_type"])

        if pred_gen != exp_gen:
            errors.append(
                {
                    "text": text[:55] + ("..." if len(text) > 55 else ""),
                    "year": year,
                    "doc_type": exp_type,
                    "routed": res["routed_backbone_model"],
                    "true": GENERATION_LABELS[exp_gen],
                    "pred": GENERATION_LABELS[pred_gen],
                    "conf": res["confidence"],
                }
            )

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    clean_acc = float(accuracy_score(clean_true, clean_pred))
    type_acc = float(accuracy_score(type_true, type_pred))
    ece = compute_ece(probs_list, y_true)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(GENERATION_LABELS)))).tolist()

    per_class = {}
    for idx, label in enumerate(GENERATION_LABELS):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p == idx)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != idx and p == idx)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p != idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[label] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    # Clean vs Noisy subgroup accuracy
    clean_sub = [(t, p) for t, p, c in zip(y_true, y_pred, clean_true) if c == 1]
    noisy_sub = [(t, p) for t, p, c in zip(y_true, y_pred, clean_true) if c == 0]
    clean_gen_acc = float(accuracy_score([x[0] for x in clean_sub], [x[1] for x in clean_sub]))
    noisy_gen_acc = float(accuracy_score([x[0] for x in noisy_sub], [x[1] for x in noisy_sub]))

    # Cohort shift check
    cohort_passed = 0
    cohort_details = []
    for text, y1, y2, exp1, exp2 in COHORT_SHIFT_PAIRS:
        r1 = pipeline.predict(text, year=y1, routing_mode=routing_mode, lexical_weight=lexical_weight)
        r2 = pipeline.predict(text, year=y2, routing_mode=routing_mode, lexical_weight=lexical_weight)
        g1, g2 = GEN2ID[r1["predicted_generation"]], GEN2ID[r2["predicted_generation"]]
        ok = (g1 in exp1) and (g2 in exp2) and (g2 > g1)
        if ok:
            cohort_passed += 1
        cohort_details.append(
            {
                "text": text[:35] + "...",
                f"year_{y1}": r1["predicted_generation"],
                f"year_{y2}": r2["predicted_generation"],
                "passed": ok,
            }
        )

    # Neutral common-word check (Feature 3)
    neutral_confs = []
    neutral_entropies = []
    for text, year in NEUTRAL_COMMON_SENTENCES:
        r = pipeline.predict(text, year=year, routing_mode=routing_mode, lexical_weight=lexical_weight)
        p = np.array([r["generation_probabilities"][g] for g in GENERATION_LABELS], dtype=np.float32)
        neutral_confs.append(float(np.max(p)))
        neutral_entropies.append(_entropy(p))

    return {
        "mode": f"{routing_mode}_lex{lexical_weight}",
        "overall_acc": round(acc, 4),
        "overall_macro_f1": round(macro_f1, 4),
        "clean_text_gen_acc": round(clean_gen_acc, 4),
        "noisy_text_gen_acc": round(noisy_gen_acc, 4),
        "clean_routing_acc": round(clean_acc, 4),
        "doc_type_4way_acc": round(type_acc, 4),
        "ece": round(ece, 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "cohort_shift_pass": f"{cohort_passed}/{len(COHORT_SHIFT_PAIRS)}",
        "cohort_details": cohort_details,
        "neutral_avg_max_conf": round(float(np.mean(neutral_confs)), 4),
        "neutral_avg_norm_entropy": round(float(np.mean(neutral_entropies)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "errors": errors,
    }


def evaluate_live_remote_streams(pipeline: AuthorGenerationPipeline, n_per_stream: int = 25) -> Dict:
    """Evaluate real unseen validation slices streamed live from HF & GitHub."""
    # Unseen KLUE-YNAT validation split (clean news)
    clean_correct = 0
    clean_total = 0
    for s in stream_hf_clean_news_supplement(split="validation", max_samples=n_per_stream):
        r = pipeline.predict(s.text, year=s.year, routing_mode="hard")
        if r["text_type_analysis"]["is_clean_text"]:
            clean_correct += 1
        clean_total += 1

    # Unseen kor_unsmile valid split (noisy community)
    noisy_correct = 0
    noisy_total = 0
    for s in stream_hf_kor_unsmile(split="valid", max_samples=n_per_stream):
        r = pipeline.predict(s.text, year=s.year, routing_mode="hard")
        if not r["text_type_analysis"]["is_clean_text"]:
            noisy_correct += 1
        noisy_total += 1

    # Unseen Everytime slice (skip first 150 used in training, take next n_per_stream -> 20대 proxy)
    et_20s_correct = 0
    et_total = 0
    for idx, s in enumerate(stream_github_everytime_dumul(max_samples=150 + n_per_stream)):
        if idx < 150:
            continue
        r = pipeline.predict(s.text, year=s.year, routing_mode="hard")
        if r["predicted_generation"] == "20대":
            et_20s_correct += 1
        et_total += 1

    return {
        "klue_ynat_val_clean_routing_acc": round(clean_correct / max(1, clean_total), 4),
        "kor_unsmile_val_noisy_routing_acc": round(noisy_correct / max(1, noisy_total), 4),
        "everytime_unseen_20s_recall": round(et_20s_correct / max(1, et_total), 4),
        "counts": {"klue_val": clean_total, "unsmile_val": noisy_total, "everytime_unseen": et_total},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AuthorGenerationPipeline comprehensively.")
    parser.add_argument("--checkpoint_dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--skip_remote_val", action="store_true")
    args = parser.parse_args()

    pipeline = AuthorGenerationPipeline(checkpoint_dir=args.checkpoint_dir)
    print("Loaded checkpoints:", pipeline.loaded_checkpoints, flush=True)

    ablation_configs = [
        ("hard", 0.0),                        # Pure Neural (no lexical scorer)
        ("hard", pipeline.lexical_weight),    # Full Hybrid Hard Routing
        ("soft", pipeline.lexical_weight),    # Full Hybrid Soft Routing
    ]

    report: Dict = {"checkpoints": pipeline.loaded_checkpoints, "ablations": {}}
    for routing, lw in ablation_configs:
        res = evaluate_mode(pipeline, routing_mode=routing, lexical_weight=lw)
        key = res["mode"]
        report["ablations"][key] = res
        print("\n" + "=" * 72)
        print(f"MODE: {key}")
        print("=" * 72)
        print(
            f"Overall Acc={res['overall_acc']*100:.1f}% | Macro-F1={res['overall_macro_f1']:.4f} | "
            f"Clean-Gen Acc={res['clean_text_gen_acc']*100:.1f}% | Noisy-Gen Acc={res['noisy_text_gen_acc']*100:.1f}%"
        )
        print(
            f"Clean/Noisy Routing Acc={res['clean_routing_acc']*100:.1f}% | 4-Way DocType Acc={res['doc_type_4way_acc']*100:.1f}% | "
            f"ECE={res['ece']:.4f} | Avg Latency={res['avg_latency_ms']} ms"
        )
        print(
            f"Cohort Shift Pass={res['cohort_shift_pass']} | "
            f"Neutral Common-Word Avg MaxConf={res['neutral_avg_max_conf']*100:.1f}% (NormEntropy={res['neutral_avg_norm_entropy']:.3f})"
        )
        print("Per-class F1:", {k: v["f1"] for k, v in res["per_class"].items()})
        print("Confusion Matrix (rows=true, cols=pred [10대..50대+]):")
        for g, row in zip(GENERATION_LABELS, res["confusion_matrix"]):
            print(f"  {g:7s}: {row}")
        if res["errors"]:
            print(f"Misclassified ({len(res['errors'])}):")
            for err in res["errors"][:10]:
                print(f"  - [{err['doc_type']}/{err['year']}] true={err['true']} pred={err['pred']} ({err['conf']*100:.0f}%) | {err['text']}")

    if not args.skip_remote_val:
        print("\n" + "=" * 72)
        print("LIVE REMOTE VALIDATION STREAMS (Unseen Splits)")
        print("=" * 72)
        remote_res = evaluate_live_remote_streams(pipeline, n_per_stream=25)
        report["live_remote_validation"] = remote_res
        print(json.dumps(remote_res, ensure_ascii=False, indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nEvaluation report saved to: {args.output_json}")


if __name__ == "__main__":
    main()
