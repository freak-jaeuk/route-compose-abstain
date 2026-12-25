"""Document Agent — 비정형 법령 검색. 한국어 하이브리드(BM25 + dense) + rerank.

파이프라인:
  질의 → BM25(kiwi 형태소) top-N  ┐
       → dense(BGE-m3-ko) top-N   ┘→ RRF 융합 → cross-encoder rerank → 고르기(statute.py) → top-k + 근거

앞의 세 단계(rank)의 dense 와 rerank 는 모델이 하고, 고르기는 코드다: 조문 번호를 적은 질문은 저장소의 조문 목록과 맞댄다.

한국어는 형태소 토크나이저 없이 BM25가 무의미하므로 kiwipiepy를 쓴다.
dense/reranker는 기본 CPU에서 돈다(RCA_DEVICE 로 바꿀 수 있다).
임베딩은 1회 계산해 캐시하고, 이후엔 로드만 한다. 캐시는 청크 파일마다 그 옆의 파일 하나(<청크 파일 이름>.emb.npz:
벡터, 청크마다 본문 sha256, 모델 이름)이고 행마다 본문 해시로 확인한다(DocAgent._load_or_build_emb). 기준 청크
파일은 이 캐시가 아직 없으면 옛 캐시 law_emb.npy(해시 없음)를 읽는다.

도구 진입점: DocAgent(...).search(query, k) → [{chunk_id, article_no, text, score, via, span}]
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from pathlib import Path

import numpy as np

from . import statute

# 장치는 환경에 맡긴다. 공유 GPU가 꽉 차 있으면 RCA_DEVICE=cpu로 내려 쓰고,
# 여유가 있으면 GPU가 CPU 코어를 잡아먹지 않는다. 추론은 결정론적이라 결과는 같다.
_DEVICE = os.environ.get("RCA_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 캐시된 모델만 사용(권한 경고·네트워크 조회 억제)

ROOT = Path(__file__).resolve().parents[3]
DATA = (ROOT / os.environ.get("RCA_DATA_DIR", "data")).resolve()   # 저장소 폴더(기본 data/; 다시 지은 저장소는 다른 폴더)
CHUNKS = DATA / "documents/law_chunks.jsonl"
EMB_CACHE = DATA / "documents/law_emb.npy"   # 기준 청크 파일의 옛 캐시(해시 없음) — 새 캐시가 없을 때만 읽는다
EMB_MODEL = "dragonkue/BGE-m3-ko"
EMB_DIM = 1024   # EMB_MODEL 의 벡터 차원 — 캐시의 폭을 이것으로 확인한다(모델을 바꾸면 함께 바꾼다)
RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"

_embedder = None
_reranker = None
_loading = threading.Lock()   # 데모 서버는 요청마다 스레드가 다르다: 첫 검색 둘이 모델을 함께 올리면 torch 가 죽는다(meta tensor)


def _emb_model():
    global _embedder
    with _loading:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(EMB_MODEL, device=_DEVICE)
    return _embedder


def _rerank_model():
    global _reranker
    with _loading:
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
    """같은 폴더의 임시 파일에 쓴 뒤 바꿔 넣는다. 읽는 쪽은 옛 파일이나 새 파일 하나만 본다. 실패하면 임시 파일을 지운다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)   # 바꿔 넣었으면 이미 없다


class DocAgent:
    def __init__(self, chunks_path: Path = CHUNKS, rebuild: bool = False):
        from kiwipiepy import Kiwi
        import bm25s

        self.chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").split("\n") if l.strip()]
        # 청크 파일마다 자기 캐시. 파일 이름 전체를 남겨 x.jsonl·x.json·x 가 캐시를 함께 쓰지 않는다
        self.emb_cache = Path(f"{chunks_path}.emb.npz")
        self.legacy = EMB_CACHE if Path(chunks_path).resolve() == CHUNKS.resolve() else None
        self.kiwi = Kiwi()

        corpus_tokens = [_tokenize(c["text"], self.kiwi) for c in self.chunks]
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)
        self.statute = statute.Statute(self.chunks)

        self.emb = self._load_or_build_emb(rebuild)

    def _load_or_build_emb(self, rebuild: bool) -> np.ndarray:
        """캐시(벡터, 청크마다 본문 sha256, 모델 이름을 담은 .npz 한 파일)를 행 수가 아니라 본문 해시로 확인한다. 모두
        맞으면 그대로 읽는다. 아니면 전부 다시 임베딩하되, 본문이 같은 청크(해시가 같은 행)는 캐시의 벡터 바이트를 그대로
        둔다 — 커밋된 trace 는 그 벡터로 만들어졌다. 새 캐시가 없는 기준 청크 파일은 옛 캐시 law_emb.npy(해시 없음)를
        행마다 새 벡터와 비교해(원소 차 1e-4 이하) 같은 행의 바이트를 둔다 — 행 수가 같을 때 같은 행 번호끼리만 비교하므로
        청크가 더해지거나 자리를 옮기면 본문이 같은 청크도 새 벡터가 된다(새 캐시는 본문 해시로 맞추므로 본문이 바뀐 청크만).
        벡터와 해시가 한 파일이라 한 번에 읽고, 쓸 때는 임시 파일에 쓴 뒤 바꿔 넣는다: 쓰다가 죽어도, 여러 프로세스가
        함께 열어도(eval/shapley.py --shard) 반쪽 파일이나 서로 다른 판의 벡터·해시를 읽지 않는다. 읽을 수 없거나
        잘렸거나, 벡터가 (청크 수 × EMB_DIM) 의 float32 가 아니거나 유한하지 않은 값이 든 캐시(옛 law_emb.npy 도)는 없는
        것으로 친다(다시 만들고, 그 행을 옮겨 쓰지도 않는다). 쓰지 못하면(읽기 전용 폴더·디스크 부족) 경고 한 줄을
        내고 메모리의 벡터를 쓴다. 모델 이름만 보고 가중치 판(revision)은 보지 않는다.
        rebuild=True 면 캐시를 읽지 않고 새로 만든다."""
        texts = [c["text"] for c in self.chunks]
        want = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        old = have = None
        if not rebuild:
            try:   # 없음·잘림·zip 손상·항목 없음 등 무엇이든 없는 캐시로 친다
                with np.load(self.emb_cache) as z:
                    old, have, model = z["emb"], z["texts"].tolist(), z["model"].item()
                if model != EMB_MODEL or not isinstance(have, list) or len(have) != len(old):
                    old = have = None
            except Exception:  # noqa: BLE001
                old = have = None
            if old is None and self.legacy is not None:   # 옛 캐시(해시 없음)
                try:
                    old = np.load(self.legacy)
                except Exception:  # noqa: BLE001
                    old = None
            if old is not None and not (old.dtype == np.float32 and old.ndim == 2 and old.shape[1] == EMB_DIM
                                        and np.isfinite(old).all()):   # 폭이 틀리면 검색의 행렬 곱이 죽는다
                old = have = None
        if have == want:
            return old
        emb = np.asarray(_emb_model().encode(texts, normalize_embeddings=True, show_progress_bar=False),
                         dtype=np.float32)
        if have is not None:
            same = {h: old[j] for j, h in enumerate(have)}   # 본문 해시 → 캐시 벡터
            emb = np.stack([same.get(h, emb[i]) for i, h in enumerate(want)]).astype(np.float32)
        elif old is not None and old.shape == emb.shape:   # 해시 없는 옛 캐시
            emb = np.where(np.all(np.abs(old - emb) <= 1e-4, axis=1)[:, None], old, emb)
        buf = io.BytesIO()
        np.savez(buf, emb=emb, texts=np.array(want), model=np.array(EMB_MODEL))
        try:
            _write_atomic(self.emb_cache, buf.getvalue())
        except OSError as e:
            print(f"임베딩 캐시를 쓰지 못했다({e}) — 메모리의 벡터를 쓴다")
        return emb

    def look(self, query: str) -> statute.Look:
        """질문에 적힌 조문 번호를 저장소의 조문 목록과 맞댄 것(모델을 쓰지 않는다)."""
        return self.statute.look(query, lambda text: [(t.form, t.tag, t.start) for t in self.kiwi.tokenize(text)])

    def rank(self, query: str, cand: int = 30) -> list[tuple[int, float]]:
        """하이브리드 검색 + rerank. 후보 (청크 번호, 재순위 점수)를 점수가 높은 것부터."""
        q_tokens = _tokenize(query, self.kiwi)
        # BM25 후보. 말뭉치와 같은 kiwi 토큰을 그대로 준다(bm25s.tokenize 로 다시 자르면 영어 규칙이 '조'·'법' 같은
        # 한 글자 낱말과 숫자를 버리고 대문자 약어를 소문자로 바꿔 말뭉치 어휘와 어긋난다). retrieve 는 맞는 청크가 k 개보다
        # 적으면 점수 0 인 청크로 채운다 — 질의 낱말이 하나도 없는 청크라 RRF 에 넣지 않는다
        if q_tokens:
            res, sc = self.bm25.retrieve([q_tokens], k=min(cand, len(self.chunks)), show_progress=False)
            bm25_ranks = [i for i, s in zip(res[0], sc[0]) if s > 0]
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
        # 넷씩: 길이가 다른 후보를 크게 묶으면 짧은 글까지 긴 글 길이로 채워 센다(CPU 시간 1300초 → 507초, 점수 차 3e-6 이하)
        scores = _rerank_model().predict(pairs, batch_size=4, show_progress_bar=False)
        return [(int(top[int(i)]), float(scores[int(i)])) for i in np.argsort(-np.asarray(scores))]

    def search(self, query: str, k: int = 5, cand: int = 30,
               min_score: float | None = None) -> list[dict]:
        """재순위가 높은 청크 k 개. min_score 를 주면 답의 근거로 쓸 것만 고른다: 조문의 내용을 번호로만 물었으면 모델을 부르지 않고
        그 조문의 청크 전부, 아니면 min_score 이상인 것(없으면 빈 목록 → 근거 불충분). min_score 이상인 것이 하나라도 있으면 바로 물은 조문의
        청크를 점수와 상관없이 맨 앞에 둔다(statute.choose)."""
        if min_score is None:
            rows = [(i, s, "search") for i, s in self.rank(query, cand)[:k]]
        else:
            look = self.look(query)
            rows = [] if look.why else self.statute.choose(look, [] if look.exact else self.rank(query, cand), k, min_score)
        return [{"chunk_id": c["chunk_id"], "article_no": c["article_no"], "article_title": c["article_title"], "text": c["text"],
                 "score": None if s is None else round(s, 4), "via": via, "span": [0, len(c["text"])], "source_id": c["chunk_id"]}
                for i, s, via in rows for c in [self.chunks[i]]]


def _selfcheck_loading() -> None:
    """여러 스레드가 첫 검색을 함께 해도 모델은 한 번씩만 올린다."""
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from unittest import mock

    made = []

    class Slow:
        def __init__(self, *a, **kw):
            time.sleep(0.05)
            made.append(self)
    with mock.patch.dict(sys.modules, sentence_transformers=SimpleNamespace(SentenceTransformer=Slow, CrossEncoder=Slow)), \
            mock.patch(f"{__name__}._embedder", None), mock.patch(f"{__name__}._reranker", None), ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda f: f(), [_emb_model, _emb_model, _rerank_model, _rerank_model]))
    assert len(made) == 2 and got[0] is got[1] and got[2] is got[3], f"모델을 {len(made)}번 올렸다"


def _selfcheck_cache() -> None:
    """임베딩 캐시 규칙과 BM25 후보(모델 없이 가짜 인코더·리랭커로). 캐시는 벡터·본문 해시·모델 이름을 담은 한 파일이고
    청크 파일 이름 전체를 이름에 남긴다. 쓰다 죽거나 다른 프로세스가 그 사이 새 캐시를 써도 벡터가 본문과 어긋나지
    않고, 잘렸거나 벡터 모양이 틀리거나 유한하지 않은 값이 든 캐시(옛 law_emb.npy 도)는 다시 만들며, 읽기 전용 폴더에서는
    경고만 낸다. 본문이 같은 행은 캐시(옛 law_emb.npy 도)의 바이트를 그대로 둔다."""
    import contextlib
    import stat
    import tempfile
    from unittest import mock

    from kiwipiepy import Kiwi

    global _embedder
    calls = []

    def truth(texts):   # 본문에서 정해지는 벡터
        return np.array([[(hashlib.sha256(t.encode()).digest()[i] / 255.0) for i in range(8)] for t in texts],
                        dtype=np.float32)

    class Fake:   # jitter 로 같은 본문의 재임베딩이 조금 다른 경우를 흉내 낸다
        jitter = 0.0

        def encode(self, texts, **kw):
            calls.append(len(texts))
            return truth(texts) + np.float32(self.jitter)

    saved, _embedder = _embedder, Fake()
    try:
        kiwi = Kiwi()   # DocAgent 를 여러 번 만드므로 형태소 분석기는 하나를 같이 쓴다(점검이 빨라진다)
        with tempfile.TemporaryDirectory() as d, mock.patch("kiwipiepy.Kiwi", lambda: kiwi), \
                mock.patch(f"{__name__}.EMB_DIM", 8):   # 가짜 인코더의 차원
            p = Path(d) / "law_chunks.jsonl"

            def write(texts, path=p):
                path.write_text("".join(json.dumps({"chunk_id": f"c{i}", "article_no": "제1조", "article_title": "",
                                                    "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(texts)),
                                encoding="utf-8")

            # 캐시는 <청크 파일 이름>.emb.npz 한 파일(곁 파일 없음). 맞으면 다시 임베딩하지 않는다
            write(["가 나", "다 라", "마 바"])
            a = DocAgent(p)
            cache = Path(d) / "law_chunks.jsonl.emb.npz"
            assert a.emb_cache == cache and sorted(x.name for x in Path(d).iterdir()) == [p.name, cache.name], \
                sorted(x.name for x in Path(d).iterdir())
            assert DocAgent(p).emb.shape == (3, 8) and calls == [3], f"캐시가 맞는데 다시 임베딩했다: {calls}"
            # 확장자만 다른 청크 파일은 제 캐시를 쓴다: 번갈아 열어도 다시 임베딩하지 않는다
            q = Path(d) / "law_chunks.json"
            write(["사 아"], q)
            for path in (q, p, q):
                DocAgent(path)
            assert calls == [3, 1], f"이름이 확장자만 다른 청크 파일이 캐시를 함께 썼다: {calls}"
            # 순서·행 수가 바뀌어도 본문이 같은 청크는 캐시의 바이트 그대로, 바뀌거나 새로 든 청크만 새 벡터
            write(["마 바", "가 나", "다 라 바뀜", "사 자"])
            Fake.jitter = 1e-6
            b = DocAgent(p).emb
            assert np.array_equal(b[:2], a.emb[[2, 0]]), "본문이 같은 행의 바이트가 바뀌었다"
            assert not np.allclose(b[2], a.emb[1]), "본문이 바뀐 청크에 옛 벡터를 썼다"
            Fake.jitter = 0.0
            # 캐시를 바꿔 넣다가(k 번째 os.replace 에서) 죽어도 다음 시작의 벡터는 제 본문의 것이다
            old_texts, new_texts = ["A 가", "B 나", "C 다", "D 라"], ["A 가", "C 다", "D 라", "E 마"]
            real_replace, real_load = os.replace, np.load
            for kill_at in (1, 2):
                write(old_texts)
                DocAgent(p)
                write(new_texts)
                n = [0]

                def dying(src, dst):
                    n[0] += 1
                    if n[0] == kill_at:
                        raise KeyboardInterrupt("바꿔 넣다 죽었다")
                    real_replace(src, dst)
                with mock.patch.object(os, "replace", dying), contextlib.suppress(KeyboardInterrupt):
                    DocAgent(p)
                assert not list(Path(d).glob("*.tmp")), "죽으면서 임시 파일을 남겼다"
                assert np.array_equal(DocAgent(p).emb, truth(new_texts)), f"{kill_at}번째 바꿔 넣기에서 죽은 뒤 어긋났다"
            # 읽는 쪽이 캐시를 연 바로 뒤 다른 프로세스가 새 캐시를 끝까지 써도(행 수는 같고 순서만 바뀜) 어긋나지 않는다
            write(old_texts)
            DocAgent(p)
            write(old_texts[::-1])
            fired = []

            def racing(f, *a_, **kw):
                z = real_load(f, *a_, **kw)
                if not fired:
                    fired.append(1)
                    DocAgent(p)   # 다른 프로세스: 새 본문으로 캐시를 끝까지 바꿔 쓴다
                return z
            with mock.patch.object(np, "load", racing):
                assert np.array_equal(DocAgent(p).emb, truth(old_texts[::-1])), "함께 연 프로세스가 어긋난 벡터를 읽었다"
            assert fired, "경쟁을 흉내 내지 못했다"
            # 잘린 캐시는 없는 것으로 친다(다시 만든다)
            write(["가 나", "다 라", "마 바"])
            DocAgent(p)
            cache.write_bytes(cache.read_bytes()[:100])
            assert np.array_equal(DocAgent(p).emb, a.emb), "잘린 캐시를 다시 만들지 않았다"
            # 해시·모델 이름이 맞아도 벡터가 (청크 수 × EMB_DIM) 의 float32 가 아니거나 유한하지 않은 값이 든 캐시는 없는
            # 것으로 친다: 그대로 쓰지도(검색의 행렬 곱이 죽는다), 순서가 바뀐 청크로 행을 옮겨 쓰지도 않는다
            texts = ["가 나", "다 라", "마 바"]
            nan = truth(texts)
            nan[1, 0] = np.nan
            for bad in (np.zeros((3, 1), np.float32), np.zeros((3, EMB_DIM + 1), np.float32), nan):
                for now in (texts, texts[::-1]):
                    np.savez(cache, emb=bad, texts=np.array([hashlib.sha256(t.encode()).hexdigest() for t in texts]),
                             model=np.array(EMB_MODEL))
                    write(now)
                    assert np.array_equal(DocAgent(p).emb, truth(now)), f"틀린 캐시를 썼다: {bad.shape} {now}"

            # BM25 가 점수 0 으로 채운 청크(질의 낱말이 하나도 없다)는 RRF 에 넣지 않는다
            class FakeRerank:
                def predict(self, pairs, **kw):
                    return np.zeros(len(pairs))
            bm25_lists, real_rrf = [], rrf
            write(["감염병 신고 의무", "가 나", "다 라", "마 바"])
            with mock.patch(f"{__name__}.rrf", lambda lists, k=60: bm25_lists.append(lists[0]) or real_rrf(lists, k)), \
                    mock.patch(f"{__name__}._reranker", FakeRerank()):
                DocAgent(p).search("감염병", k=2, cand=3)
            assert bm25_lists == [[0]], f"BM25 후보에 점수 0 인 청크가 들었다: {bm25_lists}"
            with mock.patch(f"{__name__}._reranker", type("R", (), {"predict": lambda self, pairs, **kw: np.arange(len(pairs)) / 10})()):   # 뒤의 후보일수록 높은 점수
                assert [round(s, 1) for _, s in DocAgent(p).rank("감염병")] == [0.3, 0.2, 0.1, 0.0], "점수가 높은 것부터"
                assert len(DocAgent(p).search("제1조의 감염병", min_score=0.15)) == 2 and not DocAgent(p).search("제9조의 감염병", min_score=0.15), "이 법에 없는 조문을 물었으면 점수가 높아도 답하지 않는다"
            # min_score 를 주면 번호로만 물은 조문은 모델을 부르지 않고 고른다. 다른 말이 섞였으면 점수(여기서는 모두 0)로 정한다
            with mock.patch(f"{__name__}._reranker", FakeRerank()):
                agent = DocAgent(p)
                with mock.patch.object(agent, "rank", lambda *a_: 1 / 0):
                    for q in ("제1조의 내용은", "제1조 내용 알려줘 🙏"):
                        assert [(h["chunk_id"], h["via"]) for h in agent.search(q, k=2, min_score=0.15)] == [(f"c{i}", "exact") for i in range(4)], q
                for q in ("감염병", "제1조의 감염병", "제1조가 아닌 것", "제1조에 적히지 않은 것"):   # 형태소 분석기가 자른 말로 정한다
                    assert not agent.search(q, min_score=0.15), q
                assert len(agent.search("제9조의 내용은", k=2)) == 2
                assert agent.look("제9조의 내용은").why and not agent.look("제1조의 내용은").why and not agent.look("제1조에 따른 내용").exact

            # 기준 청크 파일의 옛 캐시 law_emb.npy(해시 없음): 새 벡터와 거의 같은 행은 옛 바이트 그대로 쓰고 새 캐시에 옮긴다
            legacy = Path(d) / "law_emb.npy"
            with mock.patch(f"{__name__}.CHUNKS", p), mock.patch(f"{__name__}.EMB_CACHE", legacy):
                write(["가 나", "다 라", "마 바"])
                cache.unlink()
                np.save(legacy, a.emb)
                Fake.jitter = 1e-6
                c = DocAgent(p).emb
                assert c.dtype == np.float32 and c.tobytes() == a.emb.tobytes(), "옛 캐시의 바이트가 바뀌었다"
                n_calls = len(calls)
                assert DocAgent(p).emb.tobytes() == a.emb.tobytes() and len(calls) == n_calls, "새 캐시로 옮기지 않았다"
                # 읽기 전용 폴더: 새 캐시를 쓰지 못해도 경고 한 줄만 내고 옛 바이트의 벡터를 쓴다
                cache.unlink()
                os.chmod(d, stat.S_IRUSR | stat.S_IXUSR)
                try:
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        c = DocAgent(p).emb
                    if os.access(d, os.W_OK):   # root 는 권한과 상관없이 쓴다
                        print("읽기 전용 폴더 확인은 건너뛴다(root)")
                    else:
                        assert out.getvalue().count("임베딩 캐시를 쓰지 못했다") == 1 and not cache.exists(), out.getvalue()
                    assert c.tobytes() == a.emb.tobytes(), "읽기 전용 폴더에서 옛 캐시의 바이트가 바뀌었다"
                finally:
                    os.chmod(d, stat.S_IRWXU)
                # 잘린 옛 캐시도 다시 만든다
                Fake.jitter = 0.0
                legacy.write_bytes(legacy.read_bytes()[:100])
                assert np.array_equal(DocAgent(p).emb, a.emb), "잘린 옛 캐시를 다시 만들지 않았다"
                # 유한하지 않은 값이 든 옛 캐시도 없는 것으로 친다: 멀쩡한 행의 바이트도 옮겨 쓰지 않는다
                cache.unlink()
                bad = a.emb.copy()
                bad[1, 0] = np.inf
                np.save(legacy, bad)
                Fake.jitter = 1e-6
                assert np.array_equal(DocAgent(p).emb, a.emb + np.float32(1e-6)), "유한하지 않은 옛 캐시의 행을 옮겨 썼다"
                Fake.jitter = 0.0
    finally:
        _embedder = saved
    print("docs.py 캐시·BM25 자체 점검 OK")


if __name__ == "__main__":
    _selfcheck_loading()
    _selfcheck_cache()
    agent = DocAgent()
    print(f"색인: {len(agent.chunks)}청크, emb {agent.emb.shape}")
    assert agent.emb.shape == (len(agent.chunks), EMB_DIM), f"EMB_DIM({EMB_DIM})이 {EMB_MODEL} 의 차원과 다르다"
    for q in ["감염병의 정의와 급수 분류", "제2급감염병 신고 기한", "역학조사는 언제 하나"]:
        hits = agent.search(q, k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  [{h['score']:.2f}] {h['article_no']}({h['article_title']}) {h['text'][:55]}")
    assert agent.search("감염병 정의", k=3), "검색 결과가 있어야"
    top = agent.search("감염병예방법 제23조는 무엇을 규정하나", min_score=0.15)[0]   # 이 물음에서 제23조의 재순위 점수는 0.0002 다
    assert (top["article_no"], top["via"]) == ("제23조", "exact"), top
    # 도메인 밖 질의는 rerank 점수가 낮아 근거 게이트에서 걸러진다
    print("\ndocs.py self-check OK")
