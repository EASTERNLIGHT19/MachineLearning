"""Zero-local-storage streaming data loaders for Korean NLP generation prediction.

Design goal:
    Stream datasets directly into RAM without saving raw or processed dataset files to local disk.
    1. NIKL Modu Corpus (신문/문학/메신저/웹 말뭉치): Authorized remote URL or archive stream (zero unpack)
    2. AI Hub Korean Multi-Session Dialogue (dataSetSn=71678): Authorized remote URL or archive stream
    3. Hugging Face Datasets (smilegate-ai/kor_unsmile + optional klue/klue ynat & mrc): streaming=True
    4. GitHub HTTPS streams (Dumul-KJH/everytime_ai, joel-jo-querypie/evrytime-emotion-prediction,
       plus optional public supplements songys/Chatbot_data & e9t/nsmc)
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import tarfile
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, Iterable, Iterator, List, Optional, Sequence

import requests
from torch.utils.data import IterableDataset

from config import (
    CLEAN_DOC_TYPES,
    DATA_SOURCES,
    DEFAULT_YEAR,
    DOCTYPE2ID,
)
from data.weak_labeler import WeakGenerationLabeler, parse_metadata_age_to_label

_YEAR_RE = re.compile(r"(19[89]\d|20[0-2]\d)")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class TextSample:
    """Unified streaming sample yielded directly into memory."""

    text: str
    year: int
    doc_type: str                    # "news" | "novel" | "community" | "dialogue"
    is_clean: int                    # 1 for news/novel, 0 for community/dialogue
    generation_label: Optional[int]  # 0..4 (10대..50대 이상) or None if unlabeled
    source: str
    weight: float = 1.0              # Reliability weight (1.0 = ground truth, <1.0 = weak)

    @property
    def doc_type_id(self) -> int:
        return DOCTYPE2ID[self.doc_type]


def _clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", str(text or "")).strip()


def _extract_year(raw: object, default: int = DEFAULT_YEAR) -> int:
    if raw is None:
        return default
    m = _YEAR_RE.search(str(raw))
    if m:
        return int(m.group(1))
    return default


# =============================================================================
# Source (3): Hugging Face Datasets - smilegate-ai/kor_unsmile (streaming=True)
# =============================================================================

def stream_hf_kor_unsmile(
    split: str = "train",
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
) -> Generator[TextSample, None, None]:
    """Stream smilegate-ai/kor_unsmile directly from Hugging Face Hub without local disk storage."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0

    try:
        from datasets import load_dataset

        ds = load_dataset(
            DATA_SOURCES["hf_kor_unsmile"]["dataset_id"],
            split=split,
            streaming=True,
        )
        for row in ds:
            raw_text = _clean_text(row.get("문장", ""))
            if len(raw_text) < 5:
                continue
            sample_year = 2021 + (yielded % 4)
            wl = labeler.label_text(raw_text, year=sample_year, proxy_label=None)
            yield TextSample(
                text=wl.cleaned_text,
                year=sample_year,
                doc_type="community",
                is_clean=0,
                generation_label=wl.label,
                source="hf:smilegate-ai/kor_unsmile",
                weight=wl.confidence if wl.label is not None else 0.7,
            )
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
        return
    except Exception as exc:
        print(f"[stream_hf_kor_unsmile] datasets streaming fallback via HF API ({exc})")

    offset = 0
    page_size = 100
    while max_samples is None or yielded < max_samples:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=smilegate-ai%2Fkor_unsmile&config=default&split={split}"
            f"&offset={offset}&length={page_size}"
        )
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            break
        rows = resp.json().get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item.get("row", {})
            raw_text = _clean_text(row.get("문장", ""))
            if len(raw_text) < 5:
                continue
            sample_year = 2021 + (yielded % 4)
            wl = labeler.label_text(raw_text, year=sample_year, proxy_label=None)
            yield TextSample(
                text=wl.cleaned_text,
                year=sample_year,
                doc_type="community",
                is_clean=0,
                generation_label=wl.label,
                source="hf_api:smilegate-ai/kor_unsmile",
                weight=wl.confidence if wl.label is not None else 0.7,
            )
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
        offset += len(rows)
        if len(rows) < page_size:
            break


# =============================================================================
# Source (4): GitHub - Dumul-KJH/everytime_ai & joel-jo-querypie/evrytime-emotion-prediction
# =============================================================================

def stream_github_everytime_dumul(
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
    timeout: int = 20,
) -> Generator[TextSample, None, None]:
    """Stream Everytime posts AND short comments directly over HTTPS into RAM."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0

    for raw_url in DATA_SOURCES["github_everytime_dumul"]["raw_files"]:
        if max_samples is not None and yielded >= max_samples:
            return
        try:
            with requests.get(raw_url, stream=True, timeout=timeout, headers={"User-Agent": "python"}) as resp:
                if resp.status_code != 200:
                    continue
                resp.raw.decode_content = True
                if raw_url.endswith(".jsonl"):
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        prompt = str(obj.get("prompt", "")).replace("\n\n###\n\n", " ")
                        prompt = re.sub(r"^(제목:\s*|내용:\s*)", "", prompt)
                        text = _clean_text(prompt)
                        if len(text) < 8:
                            continue
                        sample_year = 2021 + (yielded % 4)
                        wl = labeler.label_text(text, year=sample_year, proxy_label=1, proxy_confidence=0.84)
                        yield TextSample(
                            text=wl.cleaned_text,
                            year=sample_year,
                            doc_type="community",
                            is_clean=0,
                            generation_label=wl.label,
                            source="github:Dumul-KJH/everytime_ai",
                            weight=wl.confidence,
                        )
                        yielded += 1
                        if max_samples is not None and yielded >= max_samples:
                            return
                else:
                    text_stream = io.TextIOWrapper(resp.raw, encoding="utf-8-sig", errors="replace", newline="")
                    reader = csv.DictReader(text_stream)
                    for row in reader:
                        title = _clean_text(row.get("Title", ""))
                        content = _clean_text(row.get("Content", ""))
                        merged = f"{title} {content}".strip()
                        if len(merged) >= 8:
                            sample_year = 2021 + (yielded % 4)
                            wl = labeler.label_text(merged, year=sample_year, proxy_label=1, proxy_confidence=0.84)
                            yield TextSample(
                                text=wl.cleaned_text,
                                year=sample_year,
                                doc_type="community",
                                is_clean=0,
                                generation_label=wl.label,
                                source="github:Dumul-KJH/everytime_ai",
                                weight=wl.confidence,
                            )
                            yielded += 1
                            if max_samples is not None and yielded >= max_samples:
                                return

                        # Also extract concise individual comments so 20대 includes short casual utterances
                        comments_raw = _clean_text(row.get("Comments", ""))
                        if comments_raw:
                            for seg in comments_raw.split(",")[:2]:
                                seg = seg.strip()
                                if 14 <= len(seg) <= 95:
                                    sample_year = 2021 + (yielded % 4)
                                    wl_c = labeler.label_text(seg, year=sample_year, proxy_label=1, proxy_confidence=0.80)
                                    yield TextSample(
                                        text=wl_c.cleaned_text,
                                        year=sample_year,
                                        doc_type="community",
                                        is_clean=0,
                                        generation_label=wl_c.label,
                                        source="github:Dumul-KJH/everytime_ai_comment",
                                        weight=wl_c.confidence,
                                    )
                                    yielded += 1
                                    if max_samples is not None and yielded >= max_samples:
                                        return
        except requests.RequestException as exc:
            print(f"[stream_github_everytime_dumul] Skipping {raw_url}: {exc}")


def stream_github_everytime_joel(
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
    timeout: int = 20,
) -> Generator[TextSample, None, None]:
    """Stream Everytime lecture reviews directly over HTTPS from joel-jo-querypie repo into RAM."""
    labeler = labeler or WeakGenerationLabeler()
    base = DATA_SOURCES["github_everytime_joel"]["raw_base"]
    yielded = 0

    for fname in DATA_SOURCES["github_everytime_joel"]["filenames"]:
        if max_samples is not None and yielded >= max_samples:
            return
        raw_url = base + urllib.parse.quote(fname)
        try:
            with requests.get(raw_url, stream=True, timeout=timeout, headers={"User-Agent": "python"}) as resp:
                if resp.status_code != 200:
                    continue
                resp.raw.decode_content = True
                raw_bytes = resp.content
                decoded = None
                for enc in ("utf-8-sig", "cp949", "euc-kr"):
                    try:
                        decoded = raw_bytes.decode(enc)
                        break
                    except UnicodeDecodeError:
                        continue
                if decoded is None:
                    continue
                reader = csv.DictReader(io.StringIO(decoded))
                for row in reader:
                    review = _clean_text(row.get("Reviews", "") or row.get("review", ""))
                    if len(review) < 10:
                        continue
                    # Split very long reviews to prevent length bias vs short community posts
                    snippet = review[:180].strip() if len(review) > 180 else review
                    sample_year = 2021 + (yielded % 4)
                    wl = labeler.label_text(snippet, year=sample_year, proxy_label=1, proxy_confidence=0.86)
                    yield TextSample(
                        text=wl.cleaned_text,
                        year=sample_year,
                        doc_type="community",
                        is_clean=0,
                        generation_label=wl.label,
                        source="github:joel-jo-querypie/evrytime-emotion-prediction",
                        weight=wl.confidence,
                    )
                    yielded += 1
                    if max_samples is not None and yielded >= max_samples:
                        return
        except requests.RequestException as exc:
            print(f"[stream_github_everytime_joel] Skipping {fname}: {exc}")


# =============================================================================
# Public Zero-Storage Supplementary Streams (Dialogue, Short Informal Reviews, Clean Prose)
# =============================================================================

def stream_github_chatbot_dialogue(
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
    timeout: int = 20,
) -> Generator[TextSample, None, None]:
    """Stream songys/Chatbot_data conversational dialogue pairs over HTTPS (zero local storage)."""
    labeler = labeler or WeakGenerationLabeler()
    url = "https://raw.githubusercontent.com/songys/Chatbot_data/master/ChatbotData.csv"
    yielded = 0
    try:
        with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "python"}) as resp:
            if resp.status_code != 200:
                return
            resp.raw.decode_content = True
            text_stream = io.TextIOWrapper(resp.raw, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.DictReader(text_stream)
            for row in reader:
                q = _clean_text(row.get("Q", ""))
                a = _clean_text(row.get("A", ""))
                text = f"{q} {a}".strip()
                if len(text) < 10:
                    continue
                sample_year = 2020 + (yielded % 5)
                wl = labeler.label_text(text, year=sample_year, proxy_label=None)
                yield TextSample(
                    text=wl.cleaned_text,
                    year=sample_year,
                    doc_type="dialogue",
                    is_clean=0,
                    generation_label=wl.label,
                    source="github_supplement:songys/Chatbot_data",
                    weight=wl.confidence if wl.label is not None else 0.7,
                )
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return
    except requests.RequestException as exc:
        print(f"[stream_github_chatbot_dialogue] Skipping: {exc}")


def stream_github_nsmc_reviews(
    max_samples: Optional[int] = None,
    only_labeled: bool = True,
    max_scan: int = 8000,
    labeler: Optional[WeakGenerationLabeler] = None,
    timeout: int = 20,
) -> Generator[TextSample, None, None]:
    """Stream e9t/nsmc informal Korean reviews over HTTPS to mine self-reported/lexical age samples."""
    labeler = labeler or WeakGenerationLabeler()
    url = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_train.txt"
    yielded = 0
    scanned = 0
    try:
        with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "python"}) as resp:
            if resp.status_code != 200:
                return
            resp.raw.decode_content = True
            text_stream = io.TextIOWrapper(resp.raw, encoding="utf-8", errors="replace", newline="")
            next(text_stream, None)  # header
            for line in text_stream:
                scanned += 1
                if scanned > max_scan:
                    break
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 2:
                    continue
                doc = _clean_text(parts[1])
                if len(doc) < 12:
                    continue
                sample_year = 2015 + (scanned % 10)
                wl = labeler.label_text(doc, year=sample_year, proxy_label=None)
                if only_labeled and wl.label is None:
                    continue
                yield TextSample(
                    text=wl.cleaned_text,
                    year=sample_year,
                    doc_type="community",
                    is_clean=0,
                    generation_label=wl.label,
                    source="github_supplement:e9t/nsmc",
                    weight=wl.confidence if wl.label is not None else 0.65,
                )
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return
    except requests.RequestException as exc:
        print(f"[stream_github_nsmc_reviews] Skipping: {exc}")


# =============================================================================
# Helper: Zero-Unpack JSON Streamer for Authorized Archives / Remote URLs
# =============================================================================

def _iter_json_objects_from_source(source: str, timeout: int = 30) -> Generator[Dict, None, None]:
    """Yield parsed JSON objects from a remote HTTP(S) URL or archive (.zip/.tar.gz/.json) without unpacking."""
    is_url = source.startswith("http://") or source.startswith("https://")

    def _yield_bytes(name: str, payload: bytes) -> Generator[Dict, None, None]:
        low = name.lower()
        if low.endswith(".jsonl"):
            for line in payload.decode("utf-8-sig", errors="replace").splitlines():
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        elif low.endswith(".json"):
            try:
                obj = json.loads(payload.decode("utf-8-sig", errors="replace"))
                if isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            yield item
                elif isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                return

    if is_url:
        with requests.get(source, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            low = source.lower().split("?")[0]
            if low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".tar"):
                resp.raw.decode_content = False
                with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
                    for member in tf:
                        if member.isfile() and member.name.lower().endswith((".json", ".jsonl")):
                            f = tf.extractfile(member)
                            if f is not None:
                                yield from _yield_bytes(member.name, f.read())
            elif low.endswith(".zip"):
                buf = io.BytesIO(resp.content)
                with zipfile.ZipFile(buf) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith((".json", ".jsonl")):
                            yield from _yield_bytes(name, zf.read(name))
            else:
                yield from _yield_bytes(low if low.endswith((".json", ".jsonl")) else "stream.json", resp.content)
        return

    path = Path(source)
    if not path.exists():
        print(f"[stream_loader] Source path not found (skipping): {source}")
        return

    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}:
                yield from _yield_bytes(p.name, p.read_bytes())
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".json", ".jsonl")):
                    yield from _yield_bytes(name, zf.read(name))
    elif path.suffix.lower() in {".gz", ".tgz", ".tar"} or path.name.lower().endswith(".tar.gz"):
        with tarfile.open(path, mode="r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith((".json", ".jsonl")):
                    f = tf.extractfile(member)
                    if f is not None:
                        yield from _yield_bytes(member.name, f.read())
    else:
        yield from _yield_bytes(path.name, path.read_bytes())


# =============================================================================
# Source (1): 국립국어원 모두의 말뭉치 (신문/문학/메신저/웹) Stream Loader
# =============================================================================

def _detect_nikl_doc_type(doc_id: str, doc: Dict, header_title: str) -> str:
    joined = f"{doc_id} {header_title}".upper()
    if "utterance" in doc or "MDRW" in joined or "메신저" in joined or "구어" in joined:
        return "dialogue"
    if "NWRW" in joined or "신문" in joined or "NEWS" in joined:
        return "news"
    if "문학" in joined or "소설" in joined or "NOVEL" in joined or "WRW" in joined:
        return "novel"
    if "EWRW" in joined or "웹" in joined or "WEB" in joined or "블로그" in joined:
        return "community"
    return "news" if "paragraph" in doc else "community"


def stream_nikl_modu(
    sources: Sequence[str],
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
) -> Generator[TextSample, None, None]:
    """Stream NIKL Modu Corpus (신문/문학/메신저/웹) from authorized URLs or archives without unpacking."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0

    for src in sources:
        for payload in _iter_json_objects_from_source(src):
            header = payload.get("header", {}) if isinstance(payload, dict) else {}
            header_title = str(header.get("title", ""))
            docs = payload.get("document", [])
            if isinstance(docs, dict):
                docs = [docs]

            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                doc_id = str(doc.get("id", ""))
                meta = doc.get("metadata", {}) if isinstance(doc.get("metadata"), dict) else {}
                year = _extract_year(meta.get("date") or header.get("date"), default=2020)
                doc_type = _detect_nikl_doc_type(doc_id, doc, header_title)
                is_clean = 1 if doc_type in CLEAN_DOC_TYPES else 0

                speaker_age_map: Dict[str, int] = {}
                participants = meta.get("participants") or meta.get("speaker") or []
                if isinstance(participants, list):
                    for spk in participants:
                        if not isinstance(spk, dict):
                            continue
                        sid = str(spk.get("speaker_id") or spk.get("id") or "")
                        age_lbl = parse_metadata_age_to_label(spk.get("age"), text_year=year)
                        if sid and age_lbl is not None:
                            speaker_age_map[sid] = age_lbl

                utterances = doc.get("utterance", [])
                if isinstance(utterances, list) and utterances:
                    by_speaker: Dict[str, List[str]] = {}
                    for utt in utterances:
                        if not isinstance(utt, dict):
                            continue
                        sid = str(utt.get("speaker_id", "unknown"))
                        txt = _clean_text(utt.get("original_form") or utt.get("form") or "")
                        if txt:
                            by_speaker.setdefault(sid, []).append(txt)

                    for sid, lines in by_speaker.items():
                        for idx in range(0, len(lines), 3):
                            chunk = " ".join(lines[idx : idx + 3]).strip()
                            if len(chunk) < 8:
                                continue
                            gt_label = speaker_age_map.get(sid)
                            if gt_label is not None:
                                gen_label, weight, final_text = gt_label, 1.0, chunk
                            else:
                                wl = labeler.label_text(chunk, year=year)
                                gen_label, weight, final_text = wl.label, wl.confidence, wl.cleaned_text
                            yield TextSample(
                                text=final_text,
                                year=year,
                                doc_type=doc_type,
                                is_clean=is_clean,
                                generation_label=gen_label,
                                source=f"nikl:{doc_type}",
                                weight=weight,
                            )
                            yielded += 1
                            if max_samples is not None and yielded >= max_samples:
                                return
                    continue

                paragraphs = doc.get("paragraph", [])
                if isinstance(paragraphs, list):
                    for para in paragraphs:
                        txt = _clean_text(para.get("form", "") if isinstance(para, dict) else str(para))
                        if len(txt) < 12:
                            continue
                        wl = labeler.label_text(txt, year=year)
                        yield TextSample(
                            text=wl.cleaned_text,
                            year=year,
                            doc_type=doc_type,
                            is_clean=is_clean,
                            generation_label=wl.label,
                            source=f"nikl:{doc_type}",
                            weight=wl.confidence if wl.label is not None else 0.75,
                        )
                        yielded += 1
                        if max_samples is not None and yielded >= max_samples:
                            return


# =============================================================================
# Source (2): AI Hub 한국어 멀티세션 대화 (dataSetSn=71678) Stream Loader
# =============================================================================

def stream_aihub_multisession(
    sources: Sequence[str],
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
) -> Generator[TextSample, None, None]:
    """Stream AI Hub Korean Multi-Session Dialogue (71678) directly from authorized URLs/archives."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0

    for src in sources:
        for obj in _iter_json_objects_from_source(src):
            if not isinstance(obj, dict):
                continue

            info = obj.get("FileInfo") or obj.get("info") or {}
            year = _extract_year(
                info.get("date") or info.get("file_name") or obj.get("date"),
                default=2022,
            )

            speaker_age_map: Dict[str, int] = {}
            for p in obj.get("participants", []) or []:
                if not isinstance(p, dict):
                    continue
                sid = str(p.get("participant_id") or p.get("speaker_id") or p.get("id") or "")
                persona = p.get("persona", {}) if isinstance(p.get("persona"), dict) else {}
                raw_age = p.get("age") or p.get("age_group") or persona.get("age_group") or persona.get("age")
                lbl = parse_metadata_age_to_label(raw_age, text_year=year)
                if sid and lbl is not None:
                    speaker_age_map[sid] = lbl

            persona_info = obj.get("personaInfo") or obj.get("persona_info") or obj.get("speaker_info") or {}
            if isinstance(persona_info, dict):
                for key, val in persona_info.items():
                    if isinstance(val, dict):
                        raw_age = val.get("age") or val.get("age_group") or val.get("연령")
                        lbl = parse_metadata_age_to_label(raw_age, text_year=year)
                        if lbl is not None:
                            speaker_age_map[str(key)] = lbl
                            sid = str(val.get("speaker_id") or val.get("participant_id") or "")
                            if sid:
                                speaker_age_map[sid] = lbl

            sessions = (
                obj.get("dialogue_sessions")
                or obj.get("sessionInfo")
                or obj.get("sessions")
                or [{"utterances": obj.get("utterances") or obj.get("dialogue") or []}]
            )
            if isinstance(sessions, dict):
                sessions = [sessions]

            for sess in sessions:
                if not isinstance(sess, dict):
                    continue
                turns = (
                    sess.get("turn_list")
                    or sess.get("dialog")
                    or sess.get("dialogue")
                    or sess.get("utterances")
                    or []
                )
                by_speaker: Dict[str, List[str]] = {}
                for turn in turns:
                    if not isinstance(turn, dict):
                        continue
                    sid = str(
                        turn.get("speaker")
                        or turn.get("speaker_id")
                        or turn.get("persona_id")
                        or turn.get("participant_id")
                        or "unknown"
                    )
                    txt = _clean_text(turn.get("text") or turn.get("utterance") or turn.get("content") or "")
                    if txt:
                        by_speaker.setdefault(sid, []).append(txt)

                for sid, lines in by_speaker.items():
                    for idx in range(0, len(lines), 3):
                        chunk = " ".join(lines[idx : idx + 3]).strip()
                        if len(chunk) < 8:
                            continue
                        gt_label = speaker_age_map.get(sid)
                        if gt_label is not None:
                            gen_label, weight, final_text = gt_label, 1.0, chunk
                        else:
                            wl = labeler.label_text(chunk, year=year)
                            gen_label, weight, final_text = wl.label, wl.confidence, wl.cleaned_text
                        yield TextSample(
                            text=final_text,
                            year=year,
                            doc_type="dialogue",
                            is_clean=0,
                            generation_label=gen_label,
                            source="aihub:71678_multisession",
                            weight=weight,
                        )
                        yielded += 1
                        if max_samples is not None and yielded >= max_samples:
                            return


# =============================================================================
# Optional Public HF Clean-Text Stream Supplements (klue/klue ynat + mrc)
# =============================================================================

def stream_hf_clean_news_supplement(
    split: str = "train",
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
) -> Generator[TextSample, None, None]:
    """Stream clean Korean news text from klue/klue (ynat) via streaming=True (zero local storage)."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0
    try:
        from datasets import load_dataset

        ds = load_dataset("klue/klue", "ynat", split=split, streaming=True)
        for row in ds:
            title = _clean_text(row.get("title", ""))
            if len(title) < 8:
                continue
            year = _extract_year(row.get("date"), default=2018)
            wl = labeler.label_text(title, year=year, proxy_label=None)
            yield TextSample(
                text=wl.cleaned_text,
                year=year,
                doc_type="news",
                is_clean=1,
                generation_label=wl.label,
                source="hf_supplement:klue/ynat",
                weight=wl.confidence if wl.label is not None else 0.7,
            )
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
        return
    except Exception as exc:
        print(f"[stream_hf_clean_news_supplement] datasets fallback via HF API ({exc})")

    offset = 0
    page_size = 100
    while max_samples is None or yielded < max_samples:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=klue%2Fklue&config=ynat&split={split}&offset={offset}&length={page_size}"
        )
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            break
        rows = resp.json().get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item.get("row", {})
            title = _clean_text(row.get("title", ""))
            if len(title) < 8:
                continue
            year = _extract_year(row.get("date"), default=2018)
            wl = labeler.label_text(title, year=year, proxy_label=None)
            yield TextSample(
                text=wl.cleaned_text,
                year=year,
                doc_type="news",
                is_clean=1,
                generation_label=wl.label,
                source="hf_api_supplement:klue/ynat",
                weight=wl.confidence if wl.label is not None else 0.7,
            )
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
        offset += len(rows)
        if len(rows) < page_size:
            break


def stream_hf_klue_mrc_prose(
    split: str = "train",
    max_samples: Optional[int] = None,
    labeler: Optional[WeakGenerationLabeler] = None,
) -> Generator[TextSample, None, None]:
    """Stream full-sentence clean Korean prose paragraphs from klue/klue (mrc) (zero local storage)."""
    labeler = labeler or WeakGenerationLabeler()
    yielded = 0
    seen_titles = set()
    try:
        from datasets import load_dataset

        ds = load_dataset("klue/klue", "mrc", split=split, streaming=True)
        for row in ds:
            title = _clean_text(row.get("title", ""))
            if title in seen_titles:
                continue
            seen_titles.add(title)
            ctx = _clean_text(row.get("context", ""))
            if len(ctx) < 40:
                continue
            # Take first 1-2 full sentences for clean formal prose representation
            snippet = ctx[:220].strip()
            src = str(row.get("source", ""))
            doc_type = "news" if "news" in src.lower() or "hankyoreh" in src.lower() or "acamic" in src.lower() else "novel"
            wl = labeler.label_text(snippet, year=2020, proxy_label=None)
            yield TextSample(
                text=wl.cleaned_text,
                year=2020,
                doc_type=doc_type,
                is_clean=1,
                generation_label=wl.label,
                source="hf_supplement:klue/mrc",
                weight=wl.confidence if wl.label is not None else 0.75,
            )
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
        return
    except Exception as exc:
        print(f"[stream_hf_klue_mrc_prose] Skipping: {exc}")


# =============================================================================
# Built-in Multi-Generation & Multi-Genre Calibration Seeds (In-Memory, Zero Local Files)
# Strictly disjoint from UNSEEN_BENCHMARK in evaluate.py!
# Covers all 5 generations x 4 doc types (news, novel, community, dialogue) x multiple eras.
# =============================================================================

_CALIBRATION_SEEDS: List[tuple[str, int, str, int]] = [
    # --- 10대 (0) ---
    ("오늘 학교 급식 메뉴 마라탕 나와서 개꿀이었음 수행평가 망할 뻔했는데 완전 럭키비키잖아 ㄹㅇ", 2024, "community", 0),
    ("내신 모의고사 등급컷 왜 이렇게 높냐 야자 끝나고 학원 가야 하는데 진짜 킹받네 ㅋㅋㅋ", 2024, "community", 0),
    ("이번 반배정 완전 망함 친한 애들 다 다른 반 가서 억까 레전드 찍었다", 2024, "community", 0),
    ("수시 원서 접수 마감인데 생기부 세특 아직도 다 못 채워서 멘붕 왔다", 2024, "community", 0),
    ("중간고사 수학 망해서 담임 쌤한테 불려감 정시 파이터로 갈아타야 하나 진지하게 고민 중", 2024, "community", 0),
    ("수능 끝나고 친구들이랑 탕후루 먹고 인생네컷 찍으러 감 오늘 분위기 완전 느좋", 2025, "dialogue", 0),
    ("어쩔티비 저쩔티비 아 진짜 쌤이 방학식 날에도 수행평가 내주심 실화냐", 2022, "dialogue", 0),
    ("교복 줄여 입었다가 선도부한테 걸렸어 개학 첫날부터 스불재 터짐 ㅋㅋㅋ", 2023, "dialogue", 0),
    ("야 너 오늘 도파민 터지는 쇼츠 봤냐 진짜 폼 미쳤다 ㅇㅈ", 2024, "dialogue", 0),
    ("우리 반 애들 다 학원 숙제 밀려서 야자 시간에 벼락치기 중이야 개웃김", 2024, "dialogue", 0),
    ("하이루 방가방가 오늘 야자 땡땡이치고 오락실 갈 사람 킹왕짱 재밌겠다", 2006, "community", 0),
    ("청소년 문학상 수상 소감에서 학생 작가는 학업과 교우 관계의 고민을 담담하게 서술하였다.", 2023, "news", 0),
    ("교육부는 고교 학점제 도입을 앞두고 중고등학교 내신 평가와 모의고사 출제 기조를 전면 개편한다고 밝혔다.", 2024, "news", 0),
    ("수능을 앞둔 수험생과 고3 청소년들은 급식과 자율학습 일정을 조절하며 마무리 공부에 집중하고 있다.", 2024, "news", 0),
    ("방과 후 텅 빈 교실 창가에 앉아 문제집을 넘기며 다가올 입시와 내일의 성적표를 걱정했다.", 2022, "novel", 0),
    ("교복 소매를 걷어 올린 소년은 칠판에 적힌 개학 안내와 수행평가 일정을 한참 동안 바라보았다.", 2023, "novel", 0),
    ("중학교 복도 끝 사물함을 닫으며 아이는 새로 배정된 반 친구들과의 첫 등교를 조심스레 떠올렸다.", 2024, "novel", 0),
    # --- 20대 (1) ---
    ("이번 학기 1교시 전공 교수님 과제 폭탄이라 에타에서 난리 났음 종강 언제 오냐", 2023, "community", 1),
    ("수강신청 올클 실패해서 재수강 드랍하고 교양 채워 넣었다 학식 먹고 팀플하러 가야지", 2024, "community", 1),
    ("이번 상반기 공채 자소서 30개 쓰고 드디어 인턴 취뽀 성공했다 취준생 탈출", 2024, "community", 1),
    ("토익 오픽 점수 맞추고 대외활동 수료증 챙기느라 공강 시간에도 도서관에 박혀 있음", 2024, "community", 1),
    ("중간고사 기말고사 다 망쳤는데 출석 다 하고 발표했더니 에쁠 주셨네 교수님 감사합니다", 2022, "community", 1),
    ("과방에서 밤새 팀플 피피티 만들다가 학식 먹고 1교시 겨우 출석 체크했다", 2024, "community", 1),
    ("기숙사 떨어져서 학교 앞 자취방 알아보는 중인데 개강 전에 구할 수 있을지 막막함", 2024, "community", 1),
    ("복학하고 자취방 구했는데 월세가 너무 비싸서 알바 두 개 뛰면서 갓생 사는 중", 2024, "dialogue", 1),
    ("군대 전역하고 예비군 훈련 다녀오니까 동아리 엠티 시즌이네 개강 준비해야지", 2023, "dialogue", 1),
    ("신입사원 첫 월급 받아서 자취방 가전 장만하고 친구들이랑 소확행 즐겼다", 2023, "dialogue", 1),
    ("워라밸 챙기면서 번아웃 안 오게 혼코노 가서 스트레스 풀고 왔다", 2023, "dialogue", 1),
    ("이번 학기 휴학하고 인턴 지원서랑 이력서 다듬으면서 취준에 올인하기로 했어", 2024, "dialogue", 1),
    ("싸이월드 도토리 충전해서 일촌평 남기고 미니홈피 배경음악 바꿨다 완전 훈남 선배", 2006, "community", 1),
    ("대학가 원룸촌의 주거 부담이 커지면서 청년층은 학업과 아르바이트를 병행하고 있다.", 2024, "news", 1),
    ("청년 취업난이 장기화되면서 대학 졸업 예정자와 사회 초년생의 인턴십 및 어학 시험 경쟁이 치열해지고 있다.", 2024, "news", 1),
    ("주요 대학들이 수강신청 서버를 증설하고 장학금 제도를 개편하며 재학생들의 학업 부담 완화에 나섰다.", 2023, "news", 1),
    ("졸업논문 초고를 출력해 들고 캠퍼스 벤치에 앉자, 불확실한 취업 시장과 사회 초년생의 무게가 다가왔다.", 2023, "novel", 1),
    ("자취방 작은 책상 위에서 그는 밤새 써 내려간 자기소개서를 접어 넣고 내일 있을 첫 면접을 준비했다.", 2024, "novel", 1),
    ("전역모를 옷장 깊숙이 넣어둔 청년은 복학을 앞둔 봄바람 속에서 오래된 전공 교재를 펼쳤다.", 2022, "novel", 1),
    # --- 30대 (2) ---
    ("이번 연봉협상 동결이라 이직 준비 중인데 경력직 면접 보려고 연차 쓰기도 눈치 보이네요", 2024, "community", 2),
    ("신혼집 전세대출 이자가 너무 올라서 맞벌이해도 빠듯하네요 청약 특공이나 노려봐야겠습니다", 2024, "community", 2),
    ("상견례 마치고 스드메 계약했는데 축의금 정산부터 혼수 준비까지 할 게 산더미네요", 2023, "community", 2),
    ("영끌해서 내집마련 했는데 주담대 원리금 갚느라 재테크는커녕 성과급만 기다리고 있어요", 2023, "community", 2),
    ("육아휴직 복직 앞두고 유치원 대기 신청해 두었는데 맞벌이 부부라 걱정이 많아요", 2024, "community", 2),
    ("아기 산후조리원 퇴소하고 분유랑 기저귀 갈아주느라 밤새 못 잤어요 워킹맘 육아휴직 고민됩니다", 2024, "dialogue", 2),
    ("팀장님이 야근 시켜서 회식도 빠지고 어린이집 하원 시간에 간신히 맞췄습니다", 2024, "dialogue", 2),
    ("과장 진급 앞두고 실비보험 정리하면서 와이프랑 돌잔치 장소 알아보고 있습니다", 2024, "dialogue", 2),
    ("경력 이직 제안이 왔는데 현재 회사 성과급이랑 연차 조건을 비교해보고 결정하려고요", 2024, "dialogue", 2),
    ("옛날에 싸이월드 도토리 모으고 킹왕짱 거리던 시절이 엊그제 같은데 벌써 결혼하고 육아 중이네", 2024, "dialogue", 2),
    ("수도권 신혼부부 특별공급 청약 경쟁률이 상승하면서 30대 실수요자의 주거 고민이 깊어지고 있다.", 2024, "news", 2),
    ("저출산 대책의 일환으로 정부는 맞벌이 부부의 육아휴직 기간 연장과 어린이집 보육 지원을 확대하기로 했다.", 2024, "news", 2),
    ("경력직 이직 시장이 활성화되면서 기업들은 대리 및 과장급 실무 인재 확보를 위해 연봉 협상과 성과급 체계를 손보고 있다.", 2023, "news", 2),
    ("퇴근 후 불 꺼진 거실에서 카시트와 장난감을 정리하며, 그는 직장 내 대리와 가장 사이의 균형을 되뇌었다.", 2022, "novel", 2),
    ("신혼집 식탁에 전세대출 상환표와 산후조리원 안내서를 나란히 펼쳐둔 부부는 조용히 밤을 지새웠다.", 2024, "novel", 2),
    ("돌잔치를 마친 아이를 품에 안은 워킹맘은 내일 아침 출근과 육아 사이에서 잠시 숨을 고르고 있었다.", 2023, "novel", 2),
    # --- 40대 (3) ---
    ("큰애가 사춘기 중학생이라 대치동 학군지 사교육비랑 학비 감당하기가 만만치 않네요", 2024, "community", 3),
    ("회사에서 부장 달고 임원 승진 앞두고 있는데 명퇴 이야기도 들려서 노후 준비가 걱정입니다", 2024, "community", 3),
    ("재건축 아파트 종부세랑 양도세 계산해보니 부동산 세금 부담이 예전보다 훨씬 커졌습니다", 2023, "community", 3),
    ("라떼는 하이텔 천리안 PC통신 쓰던 시절이었는데 요즘 직원들이랑 세대차이가 확 느껴집니다", 2024, "community", 3),
    ("차장 시절에는 밤새워 일했는데 이제는 건강검진 결과표 보면서 퇴직 후 은퇴 자금부터 챙기게 됩니다", 2024, "community", 3),
    ("이번 건강검진에서 내시경 받고 혈압이랑 당뇨 경계 수치 나와서 주말마다 등산 시작했습니다", 2024, "dialogue", 3),
    ("주말에 집사람이랑 애들 데리고 패밀리카로 캠핑 다녀왔는데 허리디스크가 도져서 고생했네요", 2024, "dialogue", 3),
    ("노안이 와서 스마트폰 글씨 키우고 라운딩 나가면 체력이 예전 같지 않네요 아재 소리 듣겠습니다", 2024, "dialogue", 3),
    ("방가방가 옛날 나우누리 동호회 친구들 오랜만에 만나서 골프 치고 소주 한잔 했네요", 2024, "dialogue", 3),
    ("자녀 초등학생 때부터 교육비 들어가더니 사교육 부담이 끝이 없네요 집사람과 상의 중입니다", 2024, "dialogue", 3),
    ("중견 간부층의 고용 불안과 자녀 교육비 부담이 맞물리면서 중년 가구의 재무 설계가 핵심 과제로 떠올랐다.", 2024, "news", 3),
    ("부동산 재건축 규제 완화와 종부세 개편 논의 속에서 중년 학부모층의 학군지 이동 수요가 다시 늘고 있다.", 2024, "news", 3),
    ("기업 임원 승진 문턱이 높아지고 명예퇴직 시기가 앞당겨지면서 40대 가장들의 노후 대비 우려가 커지고 있다.", 2023, "news", 3),
    ("학부모 총회를 마치고 돌아오는 길, 그는 퇴직금 정산서와 아이의 진학 안내서를 번갈아 바라보았다.", 2023, "novel", 3),
    ("건강검진 결과 봉투를 서랍에 넣은 부장은 창밖을 바라보며 어느새 사춘기에 접어든 두 자녀를 생각했다.", 2024, "novel", 3),
    ("패밀리카 트렁크에 캠핑 장비를 싣던 그는 뻐근한 허리를 두드리며 지나온 직장 생활 이십 년을 헤아렸다.", 2022, "novel", 3),
    # --- 50대 이상 (4) ---
    ("정년퇴직 앞두고 국민연금 수령액 확인해 보니 노후자금 마련을 위해 귀촌해서 텃밭 가꿀까 합니다^^", 2024, "community", 4),
    ("주말 산악회 회원들과 둘레길 다녀왔습니다^^ 날씨가 선선하니 건강이 최고입니다. 좋은 하루 되세요~~", 2024, "community", 4),
    ("자식농사 다 짓고 사위랑 손녀 재롱 보는 낙으로 삽니다. 모두 평안하시길 축복합니다^^", 2024, "community", 4),
    ("전원주택 알아보고 귀농 준비 중입니다. 기초연금과 퇴직연금으로 노년을 차분히 보내고자 합니다.", 2024, "community", 4),
    ("어제 며느리가 손주 데리고 놀러 와서 얼마나 예쁘던지요... 늘 건강하세요~~", 2024, "dialogue", 4),
    ("임플란트 치료 끝나고 백내장 검사도 받았는데 관절염 때문에 무릎이 시리네요... 보약이라도 지어 먹어야겠습니다", 2024, "dialogue", 4),
    ("환갑 기념으로 동창회 친구들이랑 계모임 여행 다녀왔습니다... 우리 시절 추억 이야기하느라 시간 가는 줄 몰랐네요^^", 2024, "dialogue", 4),
    ("고혈압 약 챙겨 드시고 환절기 감기 조심하십시오. 언제나 수고하십니다 감사 드립니다^^", 2024, "dialogue", 4),
    ("경로당 어르신들과 바둑 두고 산책 다녀오니 하루가 금방 지나갑니다... 다들 행복하세요~~", 2024, "dialogue", 4),
    ("고령화 시대에 접어들며 정년 이후 시니어 세대의 재취업과 국민연금 개혁 논의가 본격화되고 있다.", 2024, "news", 4),
    ("정부는 어르신 일자리 확대와 기초연금 인상, 백내장 및 임플란트 의료비 지원 강화를 골자로 한 노년 복지안을 발표했다.", 2024, "news", 4),
    ("귀농 귀촌을 선택하는 은퇴 시니어 인구가 늘면서 지방자치단체들은 전원주택 단지 조성과 경로당 시설 확충에 나섰다.", 2023, "news", 4),
    ("칠순을 바라보는 노신사는 마루에 앉아 젊은 시절을 회상하며 오래된 수첩의 빛바랜 글귀를 어루만졌다.", 2023, "novel", 4),
    ("젊었을 때 IMF 위기를 버텨내며 일군 가정이 이제는 손자 손녀로 가득 차니 더 바랄 것이 없습니다.", 2024, "novel", 4),
    ("정년퇴직 기념패를 책장 위에 올려둔 노부부는 이른 아침 둘레길을 걸으며 평온한 노년의 하루를 열었다.", 2024, "novel", 4),
]


def stream_calibration_seeds(repeat: int = 1) -> Generator[TextSample, None, None]:
    """Yield in-memory multi-generation & multi-genre calibration seeds (zero disk writes)."""
    for _ in range(repeat):
        for text, year, doc_type, gen_label in _CALIBRATION_SEEDS:
            yield TextSample(
                text=text,
                year=year,
                doc_type=doc_type,
                is_clean=1 if doc_type in CLEAN_DOC_TYPES else 0,
                generation_label=gen_label,
                source="in_memory:calibration_seed",
                weight=1.0,
            )


# =============================================================================
# Unified Zero-Storage Stream Aggregator & PyTorch IterableDataset
# =============================================================================

def collect_streaming_samples(
    max_per_source: int = 300,
    nikl_sources: Optional[Sequence[str]] = None,
    aihub_sources: Optional[Sequence[str]] = None,
    include_hf_unsmile: bool = True,
    include_github_everytime: bool = True,
    include_hf_clean_supplement: bool = True,
    include_public_supplements: bool = True,
    include_calibration_seeds: bool = True,
    seed_repeat: int = 2,
    seed: int = 42,
) -> tuple[List[TextSample], Dict[str, int]]:
    """Stream samples from all enabled remote/archive sources directly into RAM (zero disk writes)."""
    labeler = WeakGenerationLabeler()
    samples: List[TextSample] = []
    source_counts: Dict[str, int] = {}

    def _consume(name: str, gen: Iterable[TextSample]) -> None:
        count = 0
        for item in gen:
            samples.append(item)
            count += 1
        source_counts[name] = count

    # 1. NIKL Modu Corpus (when authorized URL/archive is supplied)
    if nikl_sources:
        _consume("nikl_modu", stream_nikl_modu(nikl_sources, max_samples=max_per_source * 2, labeler=labeler))

    # 2. AI Hub Multi-Session Dialogue 71678 (when authorized URL/archive is supplied)
    if aihub_sources:
        _consume("aihub_multisession", stream_aihub_multisession(aihub_sources, max_samples=max_per_source * 2, labeler=labeler))

    # 3. Hugging Face: smilegate-ai/kor_unsmile (streaming=True)
    if include_hf_unsmile:
        _consume("hf_kor_unsmile", stream_hf_kor_unsmile("train", max_samples=max_per_source, labeler=labeler))

    # 4. GitHub: Dumul-KJH/everytime_ai & joel-jo-querypie/evrytime-emotion-prediction (HTTPS stream)
    if include_github_everytime:
        half = max(60, max_per_source // 2)
        _consume("github_everytime_dumul", stream_github_everytime_dumul(max_samples=half, labeler=labeler))
        _consume("github_everytime_joel", stream_github_everytime_joel(max_samples=half, labeler=labeler))

    # Optional HF clean text streaming supplements (ynat news + mrc clean prose) when NIKL is absent
    if include_hf_clean_supplement and not nikl_sources:
        _consume("hf_clean_klue_ynat", stream_hf_clean_news_supplement("train", max_samples=max_per_source, labeler=labeler))
        _consume("hf_clean_klue_mrc", stream_hf_klue_mrc_prose("train", max_samples=max(80, max_per_source // 2), labeler=labeler))

    # Optional public GitHub streaming supplements (Chatbot_data dialogue + NSMC weak-labeled reviews)
    if include_public_supplements:
        _consume("github_chatbot_dialogue", stream_github_chatbot_dialogue(max_samples=max(120, max_per_source // 2), labeler=labeler))
        _consume("github_nsmc_weak_labeled", stream_github_nsmc_reviews(max_samples=max(160, max_per_source), only_labeled=True, max_scan=15000, labeler=labeler))

    # Optional balanced 5-generation in-memory calibration seeds
    if include_calibration_seeds:
        _consume("in_memory_calibration_seeds", stream_calibration_seeds(repeat=seed_repeat))

    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples, source_counts


class StreamingGenerationIterableDataset(IterableDataset):
    """PyTorch IterableDataset with reservoir shuffling for streaming training without disk I/O."""

    def __init__(
        self,
        samples: Sequence[TextSample],
        shuffle_buffer_size: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.samples = list(samples)
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[TextSample]:
        rng = random.Random(self.seed + self._epoch)
        buf: List[TextSample] = []
        for item in self.samples:
            if len(buf) < self.shuffle_buffer_size:
                buf.append(item)
            else:
                idx = rng.randrange(len(buf))
                yield buf[idx]
                buf[idx] = item
        rng.shuffle(buf)
        yield from buf
