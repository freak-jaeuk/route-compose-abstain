"""문서 스토어 청킹 — 감염병예방법 JSON을 조문 단위 청크로.

법령은 조·항·호·목이 JSON 계층으로 오므로 청킹은 파싱이 아니라 필드 매핑이다.
단, 실제 구조에는 함정이 있어 워크플로우 감사가 지적한 3가지를 처리한다:
  - 조문가지번호: 제8조와 제8조의2가 같은 키로 충돌하지 않게 (56개 존재)
  - 항/호/목이 dict 또는 list로 혼재 → 정규화
  - 항내용이 빈 문자열이고 호만 있는 조문(제2조 정의) → 호부터 이어붙임
  - 조문여부 != '조문'인 장 제목·전문(12개)은 제외

조 단위 1청크. 본문은 조문 머리 문장, 그리고 항마다 항 본문과 그 항의 호·목 순서다(호를 제 항 바로 뒤에 둔다).
조가 너무 길면(MAX_CHARS 초과) 조문 머리 문장과 항 단위로 나누고, 항이 그래도 길면(제2조 정의는 88종 나열) 그 항의
본문과 호를 따로 둔다. 어느 조각에도 조 머리(제N조(제목))를 붙여 문맥을 남긴다. 나눠도 항 본문을 버리지 않는다
(끝에서 확인한다).

입력:  data/law/idc_law.json
출력:  data/documents/law_chunks.jsonl (--out 으로 다른 경로; 저장소를 다시 지을 때는 data/ 밖의 새 경로에)
       {chunk_id, law, article_no, article_title, effective_date, text, n_chars}
       --out 의 파일 이름은 law_chunks.jsonl 이어야 한다(예: data_v2/documents/law_chunks.jsonl). 다른 이름(링크면 가리키는
       파일의 이름 — eval/qa/gold.jsonl 등 커밋된 파일)은 짓기 전에 멈추고 아무것도 쓰지 않는다.

용례:  python scripts/build_document_chunks.py [--out 경로]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAW = ROOT / "data/law/idc_law.json"
OUT = ROOT / "data/documents/law_chunks.jsonl"

MAX_CHARS = 1200        # 이보다 긴 조는 머리 문장과 항 단위로, 그래도 긴 항은 항 본문과 호 단위로 쪼갠다


def _as_list(x) -> list:
    """법제처 응답은 항목이 1개면 dict, 여럿이면 list로 준다. list로 통일."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _clean(s: str) -> str:
    """선행 공백과 <개정 ...>·<신설 ...> 마커를 정리한다."""
    s = re.sub(r"<(개정|신설|본조신설|본항신설)[^>]*>", "", s)
    return re.sub(r"\s+", " ", s).strip()


def article_id(a: dict) -> tuple[str, str]:
    """(조 식별자, 표시명). 가지번호를 반영해 제8조의2를 제8조와 구분한다."""
    no = a.get("조문번호", "")
    branch = a.get("조문가지번호")
    key = f"{no}-{branch}" if branch else no
    label = f"제{no}조의{branch}" if branch else f"제{no}조"
    return key, label


def ho_texts(hang: dict) -> list[str]:
    """한 항의 호(1. 2. …) 단위 텍스트 목록. 각 호는 하위 목(가. 나. …)까지 이어붙인다."""
    out = []
    for ho in _as_list(hang.get("호")):
        parts = [_clean(str(ho.get("호내용", "")))]
        parts += [_clean(str(m.get("목내용", ""))) for m in _as_list(ho.get("목"))]
        t = " ".join(p for p in parts if p)
        if t:
            out.append(t)
    return out


def hang_pieces(article: dict) -> list[list[str]]:
    """항마다 [항 본문, 그 항의 호…]. 호를 제 항 바로 뒤에 둔다(항 ①의 호가 마지막 항 뒤로 밀리지 않게)."""
    out = []
    for hang in _as_list(article.get("항")):
        p = [t for t in [_clean(str(hang.get("항내용", "")))] + ho_texts(hang) if t]
        if p:
            out.append(p)
    return out


def full_text(article: dict) -> str:
    """조문 머리 문장 + 항마다 항 본문과 그 호·목."""
    parts = [_clean(str(article.get("조문내용", "")))] + [t for p in hang_pieces(article) for t in p]
    return " ".join(p for p in parts if p)


def main(out: Path = OUT) -> None:
    if out.resolve().name != OUT.name:   # 링크는 가리키는 파일을 본다: 그 파일을 비우고 덮어쓰기 때문이다
        raise SystemExit(f"--out {out}: 청크 파일 이름은 {OUT.name} 이어야 한다(예: data_v2/documents/{OUT.name}). "
                         "아무것도 쓰지 않았다")
    d = json.loads(LAW.read_text(encoding="utf-8"))
    law = d["법령"]
    law_name = law.get("기본정보", {}).get("법령명_한글") or "감염병의 예방 및 관리에 관한 법률"
    eff = str(law.get("기본정보", {}).get("시행일자", ""))
    arts = _as_list(law["조문"]["조문단위"])

    chunks = []
    for a in arts:
        if a.get("조문여부") != "조문":       # 장 제목·전문 제외
            continue
        key, label = article_id(a)
        title = _clean(str(a.get("조문제목", "")))
        eff_a = str(a.get("조문시행일자", eff))
        text = full_text(a)
        if not text:
            continue

        base = {"law": law_name, "article_no": label, "article_title": title,
                "effective_date": eff_a}
        if len(text) <= MAX_CHARS:
            chunks.append({**base, "chunk_id": f"idc:{key}", "text": text,
                           "n_chars": len(text)})
        else:
            # 긴 조문은 조문 머리 문장과 항 단위로 나누고, 항이 그래도 길면 항 본문과 호를 따로 둔다.
            # 각 청크에 조 머리를 붙여 문맥 보존. 항 본문을 버리지 않는다.
            header = f"{label}({title})" if title else label
            lead = _clean(str(a.get("조문내용", "")))
            lead = lead[len(header):].strip() if lead.startswith(header) else lead
            pieces = [lead] if lead else []
            for p in hang_pieces(a):
                whole = " ".join(p)
                pieces += [whole] if len(whole) <= MAX_CHARS else p
            for i, ht in enumerate(pieces, 1):
                t = f"{header} {ht}"
                chunks.append({**base, "chunk_id": f"idc:{key}#{i}", "text": t,
                               "n_chars": len(t)})

    # 확인: 모든 항 본문이 제 조문의 청크 어딘가에 있다(나누면서 항을 버리면 멈춘다)
    joined: dict[str, str] = {}
    for c in chunks:
        joined[c["article_no"]] = joined.get(c["article_no"], "") + " " + c["text"]
    lost = [(article_id(a)[1], h.get("항번호")) for a in arts if a.get("조문여부") == "조문"
            for h in _as_list(a.get("항")) if _clean(str(h.get("항내용", "")))
            and _clean(str(h.get("항내용", ""))) not in joined.get(article_id(a)[1], "")]
    if lost:
        raise SystemExit(f"청크에서 빠진 항 {len(lost)}개: {lost[:5]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lens = [c["n_chars"] for c in chunks]
    n_art = len({c["article_no"] for c in chunks})
    print(f"{len(chunks)}청크 / {n_art}개 조문 (분할 조문 포함)")
    print(f"청크 길이: min {min(lens)} · 중앙 {sorted(lens)[len(lens)//2]} · max {max(lens)}")
    print(f"가지번호 조문 예: {[c['article_no'] for c in chunks if '의' in c['article_no']][:3]}")
    print(f"→ {out}")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:   # 확인: 이름이 law_chunks.jsonl 이 아닌 --out(링크면 가리키는 파일)은 쓰지 않는다
        gold = Path(d) / "gold.jsonl"
        gold.write_text("keep")
        (Path(d) / OUT.name).symlink_to(gold)
        for out in (gold, Path(d) / OUT.name):
            try:
                main(out)
                raise AssertionError(f"--out {out} 을 받았다")
            except SystemExit as e:
                assert "아무것도" in str(e), e
        assert gold.read_text() == "keep", "--out 으로 준 파일을 덮어썼다"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT,
                    help=f"청크 파일 경로(이름은 {OUT.name}; 기본 data/documents/{OUT.name})")
    main(ap.parse_args().out.resolve())
