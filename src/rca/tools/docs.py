"""Document Agent — 비정형 법령 검색. 한국어 하이브리드(BM25 + dense) + rerank.

파이프라인:
  질의 → BM25(kiwi 형태소) top-N  ┐
       → dense(BGE-m3-ko) top-N   ┘→ RRF 융합 → cross-encoder rerank → top-k + 근거

한국어는 형태소 토크나이저 없이 BM25가 무의미하므로 kiwipiepy를 쓴다.
dense/reranker는 기본 CPU에서 돈다(RCA_DEVICE 로 바꿀 수 있다).
임베딩은 1회 계산해 캐시하고, 이후엔 로드만 한다. 캐시는 청크 파일마다 따로 두고(기준 청크는 law_emb.npy, 다른
청크 파일은 그 옆의 <이름>.emb.npy), 곁에 둔 도장(<캐시>.stamp.json: 모델 이름과 청크마다 본문 sha256)으로 행마다
확인한다(DocAgent._load_or_build_emb).

도구 진입점: DocAgent(...).search(query, k) → [{chunk_id, article_no, text, score, span}]
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

# 장치는 환경에 맡긴다. 공유 GPU가 꽉 차 있으면 RCA_DEVICE=cpu로 내려 쓰고,
# 여유가 있으면 GPU가 CPU 코어를 잡아먹지 않는다. 추론은 결정론적이라 결과는 같다.
_DEVICE = os.environ.get("RCA_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 캐시된 모델만 사용(권한 경고·네트워크 조회 억제)

ROOT = Path(__file__).resolve().parents[3]
CHUNKS = ROOT / "data/documents/law_chunks.jsonl"
EMB_CACHE = ROOT / "data/documents/law_emb.npy"
EMB_MODEL = "dragonkue/BGE-m3-ko"
RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"

_embedder = None
_reranker = None


def _emb_model():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMB_MODEL, device=_DEVICE)
    return _embedder


def _rerank_model():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, device=_DEVICE)
    return _reranker


def _tokenize(text: str, kiwi) -> list[str]:
    """kiwi 형태소 표면형. 조사·기호는 BM25 노이즈라 실질 품사만 남긴다."""
    keep = {"NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "SL", "SN", "SH"}
    return [t.form for t in kiwi.tokenize(text) if t.tag in keep]


def rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion. 각 순위목록에서 1/(k+rank)를 합산."""
    score: dict[int, float] = {}
    for ranks in rank_lists:
        for r, idx in enumerate(ranks):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + r)
    return score


def _write_atomic(path: Path, data: bytes) -> None:
    """같은 폴더의 임시 파일에 쓴 뒤 바꿔 넣는다. 읽는 쪽은 옛 파일이나 새 파일 하나만 본다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class DocAgent:
    def __init__(self, chunks_path: Path = CHUNKS, rebuild: bool = False):
        from kiwipiepy import Kiwi
        import bm25s

        self.chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").split("\n") if l.strip()]
        # 청크 파일마다 자기 캐시: 다른 청크 파일이 기준 캐시(law_emb.npy)를 읽거나 덮지 않는다
        self.emb_cache = (EMB_CACHE if Path(chunks_path).resolve() == CHUNKS.resolve()
                          else Path(chunks_path).with_suffix(".emb.npy"))
        self.kiwi = Kiwi()

        corpus_tokens = [_tokenize(c["text"], self.kiwi) for c in self.chunks]
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)

        self.emb = self._load_or_build_emb(rebuild)

    def _load_or_build_emb(self, rebuild: bool) -> np.ndarray:
        """캐시를 행 수가 아니라 도장(모델 이름과 청크마다 본문 sha256)으로 확인한다. 맞으면 그대로 읽는다.
        아니면 전부 다시 임베딩하되, 본문이 같은 청크(도장의 본문 해시가 같은 행)는 캐시의 벡터 바이트를 그대로 둔다 —
        커밋된 trace 는 그 벡터로 만들어졌다. 도장이 없는 옛 캐시는 행마다 새 벡터와 비교해(원소 차 1e-4 이하) 같은
        행의 바이트를 둔다. 본문이 바뀐 청크만 새 벡터가 된다. 바이트가 그대로면 캐시를 다시 쓰지 않고, 쓸 때는 임시
        파일에 쓴 뒤 바꿔 넣는다(eval/shapley.py --shard 처럼 여러 프로세스가 함께 열어도 반쪽 파일을 읽지 않게).
        도장은 모델 이름만 보고 가중치 판(revision)은 보지 않는다. rebuild=True 면 캐시를 쓰지 않고 새로 만든다."""
        texts = [c["text"] for c in self.chunks]
        want = {"model": EMB_MODEL, "texts": [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]}
        stamp = self.emb_cache.with_name(self.emb_cache.name + ".stamp.json")
        old = np.load(self.emb_cache) if self.emb_cache.exists() and not rebuild else None
        try:
            have = json.loads(stamp.read_text(encoding="utf-8")) if old is not None else None
        except (OSError, ValueError):
            have = None
        if have == want and len(old) == len(texts):
            return old
        emb = np.asarray(_emb_model().encode(texts, normalize_embeddings=True, show_progress_bar=False),
                         dtype=np.float32)
        if old is not None and isinstance(have, dict) and have.get("model") == EMB_MODEL \
                and len(have.get("texts") or []) == len(old):
            same = {h: old[j] for j, h in enumerate(have["texts"])}   # 본문 해시 → 캐시 벡터
            emb = np.stack([same.get(h, emb[i]) for i, h in enumerate(want["texts"])]).astype(np.float32)
        elif old is not None and old.shape == emb.shape:   # 도장 없는 옛 캐시
            emb = np.where(np.all(np.abs(old - emb) <= 1e-4, axis=1)[:, None], old, emb)
        if old is None or not np.array_equal(emb, old):
            buf = io.BytesIO()
            np.save(buf, emb)
            _write_atomic(self.emb_cache, buf.getvalue())
        _write_atomic(stamp, json.dumps(want).encode("utf-8"))
        return emb

    def search(self, query: str, k: int = 5, cand: int = 30,
               min_score: float | None = None) -> list[dict]:
        """하이브리드 검색 + rerank. min_score 미만이면 빈 목록(→ 근거 불충분)."""
        import bm25s

        q_tokens = _tokenize(query, self.kiwi)
        # BM25 후보
        if q_tokens:
            res, _ = self.bm25.retrieve(bm25s.tokenize([" ".join(q_tokens)], show_progress=False),
                                        k=min(cand, len(self.chunks)), show_progress=False)
            bm25_ranks = list(res[0])
        else:
            bm25_ranks = []
        # dense 후보
        qv = _emb_model().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ np.asarray(qv, dtype=np.float32)
        dense_ranks = list(np.argsort(-sims)[:cand])

        fused = rrf([bm25_ranks, dense_ranks])
        top = sorted(fused, key=fused.get, reverse=True)[:cand]
        if not top:
            return []

        # cross-encoder rerank
        pairs = [(query, self.chunks[i]["text"]) for i in top]
        scores = _rerank_model().predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))[:k]

        out = []
        for rank_i in order:
            idx = top[int(rank_i)]
            c = self.chunks[idx]
            sc = float(scores[int(rank_i)])
            if min_score is not None and sc < min_score:
                continue
            out.append({"chunk_id": c["chunk_id"], "article_no": c["article_no"],
                        "article_title": c["article_title"], "text": c["text"],
                        "score": round(sc, 4), "span": [0, len(c["text"])],
                        "source_id": c["chunk_id"]})
        return out


def _selfcheck_cache() -> None:
    """임베딩 캐시 규칙(모델 없이 가짜 인코더로): 본문만 바뀐 청크는 다시 임베딩하고 나머지 행의 바이트는 두며,
    다른 경로의 청크 파일은 기준 캐시를 건드리지 않는다."""
    import tempfile

    global _embedder
    calls = []

    class Fake:   # 본문에서 정해지는 벡터. jitter 로 같은 본문의 재임베딩이 조금 다른 경우를 흉내 낸다
        jitter = 0.0

        def encode(self, texts, **kw):
            calls.append(len(texts))
            v = np.array([[(hashlib.sha256(t.encode()).digest()[i] / 255.0) for i in range(8)] for t in texts],
                         dtype=np.float32)
            return v + np.float32(self.jitter)

    saved, _embedder = _embedder, Fake()
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "law_chunks.jsonl"

            def write(texts):
                p.write_text("".join(json.dumps({"chunk_id": f"c{i}", "article_no": "제1조", "article_title": "",
                                                 "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(texts)),
                             encoding="utf-8")

            write(["가 나", "다 라", "마 바"])
            a = DocAgent(p)
            cache = p.with_suffix(".emb.npy")
            assert a.emb_cache == cache and cache.exists(), "다른 경로의 청크 파일이 제 캐시를 쓰지 않았다"
            first = cache.read_bytes()
            assert DocAgent(p).emb.shape == (3, 8) and calls == [3], f"도장이 맞는데 다시 임베딩했다: {calls}"
            write(["가 나", "다 라 바뀜", "마 바"])   # 행 수는 같고 본문 하나만 바뀌었다
            Fake.jitter = 1e-6
            b = DocAgent(p).emb
            assert np.array_equal(b[[0, 2]], a.emb[[0, 2]]), "본문이 같은 행의 바이트가 바뀌었다"
            assert not np.allclose(b[1], a.emb[1]), "본문이 바뀐 청크에 옛 벡터를 썼다"
            # 도장 없는 옛 캐시: 거의 같은 행은 그대로 두고 바뀐 행만 새 벡터로
            write(["가 나", "다 라", "마 바"])
            cache.write_bytes(first)
            cache.with_name(cache.name + ".stamp.json").unlink()
            mtime = cache.stat().st_mtime_ns
            c = DocAgent(p).emb
            assert np.array_equal(c, a.emb) and cache.stat().st_mtime_ns == mtime, "같은 캐시를 다시 썼다"
            Fake.jitter = 0.0
    finally:
        _embedder = saved
    print("docs.py 캐시 자체 점검 OK")


if __name__ == "__main__":
    _selfcheck_cache()
    agent = DocAgent()
    print(f"색인: {len(agent.chunks)}청크, emb {agent.emb.shape}")
    for q in ["감염병의 정의와 급수 분류", "제2급감염병 신고 기한", "역학조사는 언제 하나"]:
        hits = agent.search(q, k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  [{h['score']:.2f}] {h['article_no']}({h['article_title']}) {h['text'][:55]}")
    assert agent.search("감염병 정의", k=3), "검색 결과가 있어야"
    # 도메인 밖 질의는 rerank 점수가 낮아 근거 게이트에서 걸러진다
    print("\ndocs.py self-check OK")
