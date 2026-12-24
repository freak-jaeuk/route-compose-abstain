"""trace JSONL writer — 도구 호출 1회 = 1줄.

논문의 모든 정량 지표는 이 로그에서 유도된다 (ARCHITECTURE_v1.md §8).
계측을 나중에 붙이면 전체 실험을 재실행해야 하므로 1일차부터 모든 호출이 여기를 지난다.

동시성 계약: **Tracer 1개 = 파일 1개 = 프로세스 1개.**
여러 실험 조건을 병렬 실행할 때는 조건별로 파일을 분리한다 (`<--out 폴더>/<system>.jsonl`).
평가 러너의 출력 폴더는 `out_dir()` 로 정한다: 커밋된 trace(기준선)는 읽기 전용이다.
같은 파일에 여러 프로세스가 붙는 경우는 지원하지 않는다 — 락도 fsync도 두지 않는 대신
읽는 쪽(read_traces)이 끝난 시도(verdict 가 있는 `_run` 줄로 끝나고 줄을 잃지 않은 줄들)만 돌려주고, 같은 문항이 두 번 끝났으면 멈추며,
분석 단계에서 끝난 qid 가 문항 세트와 같은지 확인해 누락 실행을 잡는다.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


class Tracer:
    """append-only JSONL. run 단위 공통 필드를 매 줄에 병합한다.

    질의 단위 필드(`qid`, `step`)는 `query()` 컨텍스트가 관리한다.
    """

    def __init__(self, path: str | Path, **run_fields):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file() and self.path.stat().st_size:   # 죽은 프로세스가 쓰다 만 마지막 줄은 닫는다: 이어 쓴 줄이
            with self.path.open("rb") as f:                     # 그 조각에 붙으면 그 줄까지 깨진다
                f.seek(-1, os.SEEK_END)
                cut = f.read(1) != b"\n"
            if cut:   # 덧붙이기 모드로 쓴다: 같은 파일에 다른 Tracer 가 쓰는 중이어도 최악은 빈 줄 하나다
                with self.path.open("ab") as f:
                    f.write(b"\n")
        self.run_fields = run_fields
        self._qid: str | None = None
        self._step = 0
        self._q_t0 = 0.0

    def log(self, **fields) -> dict:
        row = {**self.run_fields, "qid": self._qid, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row

    @contextmanager
    def query(self, qid: str):
        """질의 1건의 스코프. step 번호를 1부터 다시 센다.

        종료 시 `tool="_run"` 종결 줄에 질의 전체 wall-clock(`elapsed_ms`)을 남긴다.
        도구 지연시간 합만으로는 라우터·검증기·정책 단계가 빠져 p95 지연이 과소평가된다.
        """
        prev = (self._qid, self._step, self._q_t0)
        self._qid, self._step, self._q_t0 = qid, 0, time.perf_counter()
        summary: dict = {}
        try:
            yield summary
        finally:
            self.log(
                step=self._step + 1,
                tool="_run",
                elapsed_ms=int((time.perf_counter() - self._q_t0) * 1000),
                **summary,
            )
            self._qid, self._step, self._q_t0 = prev

    @contextmanager
    def step(self, tool: str, tool_input: dict, **extra):
        """with tracer.step(...) as rec: rec['output'] = ...

        지연시간·예외를 자동 기록한다. 예외는 ok=False 로 남기고 그대로 전파한다.
        """
        self._step += 1
        rec: dict = {
            "step": self._step,
            "tool": tool,
            "input": tool_input,
            "output": None,
            "ok": True,
            "error": None,
            "retry": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            **extra,
        }
        t0 = time.perf_counter()
        try:
            yield rec
        except BaseException as e:  # noqa: BLE001 - 실패도 실험 데이터다(Ctrl-C 로 끊긴 호출도 ok 가 아니다)
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            self.log(**rec)


def read_traces(path: str | Path) -> tuple[list[dict], list[str]]:
    """파일 하나 또는 디렉터리 바로 아래의 *.jsonl 파일을 읽는다. 하위 폴더는 이름이 .jsonl 로 끝나도 읽지 않는다:
    러너는 --out 폴더 바로 아래에 조건별 파일을 쓰므로 폴더 하나가 실행 하나이고, 하위 폴더까지 읽으면 그 안에 둔
    다른 실행이 분석에 섞인다.

    반환 `(rows, corrupt)`. rows 에는 끝난 시도의 줄만 든다. 시도 = Tracer.query 한 번이 쓴 줄들(같은 qid, step 이
    늘다가 `_run` 줄로 끝난다)이고, verdict 가 있는 `_run` 줄로 끝나고 줄을 잃지 않아야 끝난 시도다: step 이 1부터
    `_run` 줄까지 빠짐없이 이어지고, 첫 줄과 `_run` 줄 사이에 깨진 줄(어느 시도의 줄이었는지 모른다)이 없어야 한다.
    깨진 줄(JSON·UTF-8 이 아닌 줄 — 프로세스가 쓰다 죽은 줄), 예외·Ctrl-C 로 끝난 시도(verdict 없는 `_run`), 죽은
    프로세스가 남긴 시도(`_run` 줄 없음), 줄을 잃은 시도는 rows 에 넣지 않고 이유를 corrupt 에 적는다(조용히 버리지
    않는다). 러너는 그 문항을 이어 돌 때 다시 돈다(done_qids). 같은 (system, qid) 의 끝난 시도가 둘이면(두 실행이 한
    파일이나 한 폴더에 섞였다) 어느 쪽도 고를 수 없으니 멈춘다(SystemExit). 없는 경로와 읽을 수 없는 파일도 멈춘다.
    """
    p = Path(path)
    if not p.exists():   # 분석 스크립트에 준 폴더 이름이 틀렸거나 아직 돌리지 않은 경우: traceback 대신 이유를 말한다
        raise SystemExit(f"{p}: 없는 경로다 — 읽을 trace 폴더(또는 파일)를 준다")
    rows: list[dict] = []
    corrupt: list[str] = []
    done: dict = {}   # (system, qid) → 끝난 시도의 `_run` 줄 위치
    for f in _trace_files(p):
        open_: dict = {}   # (system, qid) → `_run` 줄이 아직 오지 않은 시도의 줄들(데모 서버는 질의를 겹쳐 쓴다)
        hit: set = set()   # 시작한 뒤에 깨진 줄이 끼어든 열린 시도
        try:
            fh = f.open("rb")   # 줄은 b"\n" 에서만 자른다(JSON 문자열 안의 U+2028 등은 줄바꿈이 아니다)
        except OSError as e:
            raise SystemExit(f"{f}: 읽지 못했다 — {e}")
        with fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as e:   # JSON 이 아니거나 UTF-8 이 아닌 줄(쓰다 잘린 줄)
                    corrupt.append(f"{f}:{lineno}: {e}")
                    hit |= open_.keys()   # 열린 시도 가운데 어느 것의 줄이었는지 모른다
                    continue
                if not isinstance(row, dict):
                    corrupt.append(f"{f}:{lineno}: 객체가 아닌 줄")   # Tracer 의 줄이 아니다(시도의 줄을 잃은 것이 아니다)
                    continue
                key = (row.get("system"), row.get("qid"))
                attempt = open_.setdefault(key, [])
                if attempt and not row.get("step", 0) > attempt[-1].get("step", 0):   # step 이 1부터 다시 셌다
                    corrupt.append(f"{f}:{lineno}: qid {key[1]} 의 앞 시도가 `_run` 줄 없이 끊겼다(죽은 프로세스) "
                                   f"— 줄 {len(attempt)}개를 뺀다")
                    attempt.clear()
                    hit.discard(key)
                attempt.append(row)
                if row.get("tool") != "_run":
                    continue
                del open_[key]
                broken = key in hit
                hit.discard(key)
                if "verdict" not in row:
                    corrupt.append(f"{f}:{lineno}: qid {key[1]} 의 시도가 verdict 없이 끝났다(예외·Ctrl-C) "
                                   f"— 줄 {len(attempt)}개를 뺀다")
                    continue
                steps = [r.get("step") for r in attempt]
                if broken or steps != list(range(1, len(attempt) + 1)):   # 중간 줄이 깨졌거나 빠졌다
                    corrupt.append(f"{f}:{lineno}: qid {key[1]} 의 시도가 줄을 잃고 끝났다("
                                   + ("사이에 깨진 줄이 있다" if broken else f"step {steps}") + f") — 줄 {len(attempt)}개를 뺀다")
                    continue
                if key in done:
                    raise SystemExit(f"{f}:{lineno}: {key[0]} 의 {key[1]} 이 {done[key]} 에서도 끝났다 — 두 실행이 "
                                     "섞였다(한 파일에 둘이 붙었거나 같은 조건의 trace 가 다른 파일에도 있다)")
                done[key] = f"{f}:{lineno}"
                rows += attempt
        corrupt += [f"{f}: qid {k[1]} 의 시도가 `_run` 줄 없이 끝났다(죽은 프로세스이거나 아직 도는 실행) "
                    f"— 줄 {len(a)}개를 뺀다" for k, a in open_.items()]
    return rows, corrupt


def _trace_files(p: Path) -> list[Path]:
    """read_traces 가 읽는 파일: 폴더면 바로 아래의 *.jsonl 보통 파일, 파일이면 그것."""
    return sorted(f for f in p.glob("*.jsonl") if f.is_file()) if p.is_dir() else [p]


def _qids(f: Path) -> set:
    """f 의 읽을 수 있는 모든 줄의 qid — 끝나지 않은 시도의 줄도 든다. 읽지 못하면 멈춘다."""
    try:
        lines = f.read_bytes().split(b"\n")   # splitlines 는 JSON 문자열 안의 U+2028 등에서도 자른다
    except OSError as e:
        raise SystemExit(f"{f}: 읽지 못해 어느 문항의 trace 인지 확인할 수 없다 — {e}")
    seen = set()
    for line in lines:
        try:
            seen.add(json.loads(line).get("qid"))
        except (ValueError, AttributeError, TypeError):   # 빈 줄·잘린 줄(UTF-8 이 아닌 조각도)·객체가 아닌 줄은 따지지 않는다
            pass
    return seen - {None}


def all_qids(path: str | Path) -> set:
    """read_traces 가 읽는 파일들의 모든 줄의 qid. 문항 세트 검사는 이것으로 한다: read_traces 의 rows 는 끝난 시도만
    담으므로 다른 문항 세트가 남긴 끝나지 않은 줄을 보지 못한다."""
    return set().union(*map(_qids, _trace_files(Path(path))))


_ROOT = Path(__file__).resolve().parents[2]


_GIT_TIMEOUT = 120   # 초


def _git(top: Path, *args: str) -> subprocess.CompletedProcess:
    """top 에서 git 을 돌린다. GIT_DIR·GIT_INDEX_FILE 같은 변수를 물려받으면 git 이 top 이 아닌 다른 저장소나
    색인을 읽으므로 GIT_* 는 넘기지 않는다. replace ref(refs/replace/*)는 ls-tree 가 보는 커밋·트리를 바꿔 보이게 하므로
    무시한다. 부분 복제본(partial clone)에 없는 객체는 원격에서 받아 오지 않는다(GIT_NO_LAZY_FETCH, git 2.44 부터):
    받아 오면 확인만 하려던 체크아웃의 객체 폴더가 바뀌고 네트워크와 인증을 기다린다. git 을 실행하지 못하거나
    _GIT_TIMEOUT 초 안에 끝나지 않으면(.git 안의 FIFO 를 열면 끝없이 기다린다) 확인할 수 없으니 멈춘다."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_NO_LAZY_FETCH": "1"}
    try:
        return subprocess.run(["git", "--no-replace-objects", "-C", str(top), *args], capture_output=True, env=env,
                              timeout=_GIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"git {args[0]} 실행이 {_GIT_TIMEOUT}초 안에 끝나지 않았다({top}) — 커밋된 파일을 확인할 수 "
                         "없다(.git 안에 FIFO 같은 특수 파일이 있으면 git 이 그것을 열다 멈춘다)")
    except OSError as e:
        raise SystemExit(f"git 을 실행하지 못해 {top} 의 커밋된 파일을 확인할 수 없다: {e}")


def _git_version() -> tuple[int, int]:
    """git 의 (주, 부) 버전. 'git version 2.39.2 (Apple Git-143)'·'git version 2.45.1.windows.1' 꼴을 읽는다. 지금 폴더에
    들어갈 수 없어도 되게 / 에서 돌린다. 읽지 못하면(-C 가 없는 git 1.8.5 미만 등) (0, 0)."""
    try:
        major, minor = os.fsdecode(_git(Path("/"), "version").stdout).split()[2].split(".")[:2]
        return int(major), int(minor)
    except (IndexError, ValueError):
        return 0, 0


def _tracked(top: Path) -> list[Path]:
    """git 체크아웃 top 의 색인에 있는 파일과 HEAD 에 커밋된 파일. 확인할 수 없으면 멈춘다.

    top/.git 이 있어도 git 이 top 을 체크아웃으로 읽지 않으면(빈 .git 폴더 등) 다른 저장소를 답하므로 멈춘다.
    색인 파일이 없으면 ls-files 가 빈 목록을 내므로 HEAD 의 파일도 본다(_head_commit). HEAD 가 가리키는 커밋의 파일
    목록을 읽지 못하면(객체가 없거나 깨졌거나, 부분 복제본이 받아 오지 않은 트리) 멈춘다. HEAD 가 커밋을 가리키지 않으면(브랜치 ref 가 비었거나 깨졌거나
    사라졌을 때, orphan 브랜치, 커밋이 아닌 객체를 가리킬 때 — 빈 트리면 ls-tree 가 빈 목록을 낸다; 커밋을 가리키는
    태그는 그 커밋으로 푼다) 커밋이 없는 저장소라고 확인될 때만 색인만 본다(_maybe_commit).
    """
    r = _git(top, "rev-parse", "--show-toplevel")
    if r.returncode or Path(os.fsdecode(r.stdout).removesuffix("\n")).resolve() != top:   # 경로 끝의 공백은 경로다
        got = os.fsdecode(r.stdout).removesuffix("\n") or os.fsdecode(r.stderr).strip()
        raise SystemExit(f"{top} 에 .git 이 있는데 git 이 그 폴더를 체크아웃으로 읽지 않는다(git 의 답: {got}) "
                         "— 커밋된 파일을 확인할 수 없다")
    noise = set(os.fsdecode(r.stderr).splitlines())   # 설정 경고처럼 git 이 어느 명령에나 붙이는 줄
    cmds = [("ls-files", "-z")]
    if commit := _head_commit(top):
        cmds.append(("ls-tree", "-r", "-z", "--name-only", commit))
    elif why := _maybe_commit(top, noise):   # HEAD 가 커밋을 가리키지 않는다
        raise SystemExit(f"{top}: HEAD 가 커밋을 가리키지 않는데 커밋이 없는 저장소인지 확인하지 못했다({why}) "
                         "— 커밋된 파일을 확인할 수 없다")
    names = set()
    for cmd in cmds:
        r = _git(top, *cmd)
        if r.returncode:
            raise SystemExit(f"git {cmd[0]} 실패({top}) — 커밋된 파일을 확인할 수 없다: {os.fsdecode(r.stderr).strip()}")
        names.update(os.fsdecode(r.stdout).split("\0"))
    return [top / f for f in names if f]


def _head_commit(top: Path) -> str | None:
    """체크아웃 top 의 HEAD 가 가리키는 커밋의 id. 커밋을 가리키지 않으면 None.

    rev-parse 처럼 'HEAD' 를 이름으로 풀면 git 은 HEAD 가 아무것도 가리키지 않을 때(가리키는 브랜치가 없을 때,
    reftable 저장소에서 HEAD 기록을 잃었을 때) 이름이 HEAD 인 태그 같은 다른 ref 로 푼다. show-ref --verify 는
    HEAD 자체만 읽는다(브랜치를 가리키면 그 브랜치를 정확한 이름으로). git 2.12 미만의 show-ref 는 HEAD 를 읽지 못해
    모든 체크아웃이 HEAD 가 커밋을 가리키지 않는 것처럼 보이므로 멈춘다.
    """
    r = _git(top, "show-ref", "--verify", "--hash", "HEAD")
    if r.returncode:
        if (v := _git_version()) < (2, 12):
            raise SystemExit(f"git {v[0]}.{v[1]} 의 show-ref 는 HEAD 를 읽지 못한다(git 2.12 부터) — {top} 의 커밋된 "
                             "파일을 확인할 수 없다. git 2.12 이상으로 돌린다")
        return None
    r = _git(top, "rev-parse", "-q", "--verify", os.fsdecode(r.stdout).strip() + "^{commit}")
    return os.fsdecode(r.stdout).strip() if r.returncode == 0 else None


def _maybe_commit(top: Path, noise: set[str]) -> str | None:
    """HEAD 가 커밋을 가리키지 않는 체크아웃 top 이 커밋이 없는 저장소인지 확인하지 못한 이유. 확인되면 None.

    git 은 목록을 읽지 못한 ref 폴더, 읽지 못한 reflog·reftable·pack 파일과 제 색인(.idx)이 없는 pack 을 대개 아무 말
    없이 건너뛰므로, 먼저 저장소의 ref·reflog·객체 폴더(다른 worktree 의 것도)의 모든 파일이 읽을 수 있는 보통
    파일이고(FIFO 는 git 이 열다 멈춘다) 모든 pack 에 제 색인이 있는지 본다(_pack_ok). 그 안의 폴더 링크는 따라가지
    않으므로(제 폴더를 가리키는 링크 둘이면 끝없이 돈다) 있으면 확인하지 못한 것으로 본다. 그다음 ref·reflog 가 커밋에
    닿지 않고, 객체 저장소에 커밋 객체도 읽지 못한 객체도 없고, git 이 오류나 경고를 내지 않아야 한다(noise: 설정
    경고처럼 git 이 어느 명령에나 붙이는 줄은 뺀다). objects/info/alternates 가 있는 저장소(다른 저장소의 객체 폴더를
    빌려 쓴다; 빈 파일이어도)는 그 폴더를 확인하지 않으므로 확인하지 못한 것으로 본다: 그 폴더를 열지 못하면 git 은 오류
    줄만 내고 그 폴더 없이 답하는데, git 2.56 은 (2.47 과 달리) 그 줄을 저장소를 여는 모든 명령에 붙여 noise 로
    걸러진다. ref·reflog·HEAD 를 바깥 폴더에 두는 저장소(git 2.54 부터 extensions.refStorage 에 files://·reftable:// 로
    적는다)도 그 폴더를 걷지 않으므로 확인하지 못한 것으로 본다(git 은 거기서 읽지 못한 ref 폴더·reflog·reftable
    파일이나 사라진 폴더에 아무 말이 없다). ref·reflog·색인을 모두 잃고 커밋 객체도 잃은 저장소는 커밋이 없는 저장소와
    구별하지 못한다. 커밋 객체가 내용이 깨진 색인(제 pack 의 체크섬은 맞지만 오프셋이 틀린 색인)을 가진 pack 에만 남은
    저장소도 그렇다: git 은 객체를 읽을 때 색인을 검사하지 않아 커밋을 다른 객체로 읽는다(git verify-pack 은 알아본다).
    """
    r = _git(top, "rev-parse", "--git-common-dir")   # 다른 worktree 의 HEAD·reflog 도 이 폴더의 worktrees/ 아래에 있다
    if r.returncode:
        return f"git rev-parse 실패: {os.fsdecode(r.stderr).strip()}"
    common = top / os.fsdecode(r.stdout).removesuffix("\n")
    pack = common / "objects" / "pack"
    for p in (common / name for name in ("refs", "logs", "reftable", "packed-refs", "objects", "worktrees")):
        if not os.path.lexists(p):
            continue
        errors, files, links = [], [], []   # 목록을 읽지 못한 폴더, 파일, 따라가지 않는 폴더 링크
        for d, ds, fs in os.walk(p, onerror=errors.append) if os.path.isdir(p) else [(p.parent, [], [p.name])]:
            files += [Path(d, f) for f in fs]
            links += [Path(d, x) for x in ds if os.path.islink(Path(d, x))]
        bad = [*map(str, errors), *(f"{f} 를 읽을 수 없다" for f in files if not os.access(f, os.R_OK)),
               *(f"{f} 가 보통 파일이 아니다(FIFO·소켓·장치나 끊긴 링크)" for f in files if not os.path.isfile(f)),
               *(f"{f} 가 폴더 링크다" for f in links),
               *(f"{f} 의 색인(.idx)이 없거나 다른 pack 의 것이다" for f in files
                 if f.parent == pack and f.suffix == ".pack" and not _pack_ok(f))]
        if bad:
            return bad[0]
    if os.path.lexists(alternates := common / "objects" / "info" / "alternates"):
        return f"{alternates} 가 있다 — 빌려 쓰는 다른 저장소의 객체 폴더는 확인하지 않는다"
    r = _git(top, "config", "--local", "--get-all", "extensions.refstorage")   # git 도 저장소 제 설정 파일에서만 읽는다
    if r.returncode not in (0, 1):   # 1: 적힌 값이 없다
        return f"git config 실패: {os.fsdecode(r.stderr).strip()}"
    if "://" in (where := os.fsdecode(r.stdout).strip()):
        return f"ref 를 둘 곳을 extensions.refStorage 에 따로 적었다({where}) — 그곳은 확인하지 않는다"
    for cmd, found in ((("rev-list", "-n1", "--all", "--reflog"), "다른 ref 나 reflog 에 커밋이 있다"),
                       (("cat-file", "--batch-all-objects", "--batch-check=%(objecttype)"),
                        "ref·reflog 로는 닿지 않는 커밋 객체나 읽지 못한 객체가 있다")):
        r = _git(top, *cmd)
        err = [line for line in os.fsdecode(r.stderr).splitlines() if line not in noise]   # 읽지 못한 것을 경고로만 알린다
        out = os.fsdecode(r.stdout).split()   # cat-file: 객체마다 종류 하나, 읽지 못한 객체는 '<id> missing'
        if r.returncode or err or (out if cmd[0] == "rev-list" else set(out) - {"blob", "tree", "tag"}):
            return "; ".join(err) or (f"git {cmd[0]} 실패" if r.returncode else found)
    return None


def _pack_ok(pack: Path) -> bool:
    """pack 옆에 그 pack 의 색인(.idx)이 있는가. git 은 색인에 적힌 객체가 필요할 때만 pack 을 열어 둘을 맞춰 보므로
    색인이 없거나 다른 pack 의 색인이 붙은 pack 은 말없이 건너뛴다. pack 은 끝에 제 체크섬을, 색인은 끝에 그 pack 의
    체크섬과 제 체크섬을 둔다(SHA-1 저장소는 20바이트씩, SHA-256 저장소는 32바이트씩)."""
    idx = pack.with_suffix(".idx")
    if not (os.path.isfile(pack) and os.path.isfile(idx)):   # FIFO 는 열면 멈춘다
        return False
    try:
        with open(pack, "rb") as p, open(idx, "rb") as i:
            p.seek(-32, os.SEEK_END)
            i.seek(-64, os.SEEK_END)
            tail, itail = p.read(), i.read()
    except OSError:
        return False
    return any(tail[-n:] == itail[-2 * n:-n] for n in (20, 32))


def _why_not(p: Path) -> str | None:
    """p(절대 경로)에 평가 출력을 쓰면 안 되는 이유. 써도 되면 None.

    커밋된 trace 는 읽기 전용 기준선이다. 러너는 폴더 안의 파일에 이어 쓰고 이미 있는 qid 는 건너뛰므로,
    기준선 폴더에 쓰면 빠진 qid 만 지금 코드로 채워 기준선을 섞는다. 그래서 다음을 거부한다.
    - 폴더가 아니라 파일인 경로, 이 저장소의 루트와 그것을 담는 폴더
    - p 를 담는 모든 git 체크아웃(다른 복제본·worktree, 안에 만든 저장소의 바깥 저장소도)에서 커밋된 파일을 담은
      폴더, 그리고 커밋된 *.jsonl 이 든 폴더 안의 폴더(기준선 폴더 안에 새 파일이 생겨 함께 커밋되기 쉽다)
    - 이 저장소 안에서는 eval/out 아래가 아닌 모든 곳. 그래서 .git 이 없거나 새로 만든 저장소인 사본(zip 등)도
      제 기준선 폴더를 막는다
    - 폴더 바로 아래의 심볼릭 링크와 하드 링크된 파일(이어 쓰면 링크 너머의 파일이 바뀐다), 파일도 폴더도 아닌 것
      (FIFO 는 열면 상대가 열 때까지 멈추고, 소켓은 열리지 않고, 장치 파일은 멈추거나 끝없이 읽힐 수 있다). 러너와
      분석은 폴더 바로 아래 파일만 쓰고 읽으므로 하위 폴더 안은 보지 않는다. 목록을 읽을 수 없는 폴더는 확인할 수
      없으니 거부한다
    git 체크아웃 밖의 폴더는 git 없이 판단한다. 커밋된 폴더는 실제 경로 위쪽의 .git(끊긴 링크여도)과 이 저장소 안의
    경로 이름으로만 알아보므로 다음은 알아보지 못한다: 다른 마운트(bind mount·컨테이너 볼륨 등)로 닿은 폴더(이 저장소의
    eval/ 나 eval/runs 를 다른 경로에 마운트한 경우도; 체크아웃 전체를 마운트하면 .git 으로 알아본다), 대소문자만 다른
    경로(대소문자를 무시하는 파일 시스템)로 닿은 다른 체크아웃의 폴더, 자기 .git(파일이나 폴더)이 없는 작업 트리
    (GIT_DIR 로 저장소를 가리키는 경우 등), 다른 곳으로 옮기고 그 자리에 링크를 둔 커밋된 폴더(링크를 따라가 파일이 옮겨 간
    폴더로 판단한다), ref·reflog·색인을 모두 잃고 커밋 객체도 잃었거나 내용이 깨진 색인을 가진 pack 에만 남은 체크아웃.
    """
    if p.exists() and not p.is_dir():
        return "폴더가 아니라 파일이다"
    if _ROOT.is_relative_to(p):
        return "이 저장소의 루트이거나 저장소를 담는 폴더다"
    for top in (d for d in (p, *p.parents) if os.path.lexists(d / ".git")):   # 끊긴 링크인 .git 도 체크아웃 표시다
        tracked = _tracked(top)
        if any(f.is_relative_to(p) for f in tracked):
            return f"git 이 추적하는(커밋된) 파일을 담고 있다 — 체크아웃 {top}"
        if any(p.is_relative_to(f.parent) for f in tracked if f.name.endswith(".jsonl")):   # 읽는 쪽 glob 과 같다
            return f"커밋된 trace(*.jsonl)가 든 폴더 안이다 — 체크아웃 {top}"
    if p.is_relative_to(_ROOT) and not p.is_relative_to(_ROOT / "eval/out"):
        return "이 저장소 안에서는 eval/out 아래에만 쓴다"
    if p.is_dir():   # 러너와 분석은 폴더 바로 아래 파일만 쓰고 읽는다
        try:
            with os.scandir(p) as entries:
                for f in entries:
                    if f.is_symlink() or (f.is_file() and f.stat().st_nlink > 1):
                        return f"{f.path} 가 링크다 — 이어 쓰면 링크 너머의 파일이 바뀐다"
                    if not (f.is_file() or f.is_dir()):
                        return f"{f.path} 가 파일도 폴더도 아니다(FIFO·소켓·장치) — 열면 멈추거나 열리지 않거나 끝이 없다"
        except OSError as e:
            raise SystemExit(f"{p}: 읽을 수 없는 폴더라 링크가 있는지 확인하지 못했다 — {e}")
    return None


def _same_repo(root: Path) -> None:
    """부르는 스크립트의 저장소 루트(root)가 rca 패키지를 불러온 저장소(_ROOT)와 다르면 멈춘다. 다르면(eval/ 만 복사해
    PYTHONPATH 로 다른 체크아웃의 src 를 쓸 때, src 가 다른 체크아웃을 가리키는 링크일 때, 다른 체크아웃의 rca 를
    이미 불러온 노트북에서 스크립트를 돌릴 때) 상대 경로·기준선·결과 JSON 이 rca 쪽 저장소를 따라가 그 저장소의
    커밋된 결과를 덮는다."""
    if Path(root).resolve() != _ROOT:
        raise SystemExit(f"이 스크립트의 저장소({Path(root).resolve()})와 rca 패키지를 불러온 저장소({_ROOT})가 다르다 "
                         "— 경로와 기준선이 다른 저장소를 따라가니 멈춘다. 스크립트가 든 저장소의 src 로 돌린다")


def check_out(path: str | Path, what: str = "새 trace", *, root: Path) -> Path:
    """평가 출력을 쓸 폴더의 절대 경로. 상대 경로는 저장소 루트 기준이다. 쓰면 안 되는 폴더면 멈춘다(SystemExit).
    root 는 부르는 스크립트의 저장소 루트다(_same_repo)."""
    _same_repo(root)
    p = (_ROOT / path).resolve()
    why = _why_not(p)
    if why:
        raise SystemExit(f"{path}: {what} 쓰기를 거부한다 — {why}. "
                         "eval/out/<이름> 이나 git 체크아웃 밖의 폴더를 쓴다")
    return p


def run_tags(engine: str) -> dict:
    """러너가 문항마다 `_run` 줄에 적는 실행 조건: 실행판(--engine)과 저장소 폴더(RCA_DATA_DIR, 기본 data). out_dir(tags=)
    로 이어 쓸 폴더의 끝난 줄과 맞춰 본다."""
    return {"engine": engine, "data": os.environ.get("RCA_DATA_DIR", "data")}


def out_dir(path: str | Path, qids, make: bool = True, *, root: Path, tags: dict | None = None,
            resume: bool = True) -> Path:
    """평가 러너가 새 trace 를 쓸 폴더. check_out 을 통과해야 하고, 폴더 바로 아래 trace(*.jsonl — read_traces 가
    읽는 파일)의 qid 가 모두 이 러너의 문항(qids)이어야 한다: 문항 세트가 다른 러너가 같은 폴더를 쓰면, 조건 이름이
    겹치는 파일(proposed.jsonl 등)에는 두 세트가 섞이고 그 폴더를 읽는 분석에도 섞인다. 도구 줄만 남은 중단 실행도
    센다. 같은 문항이 두 번 끝난 trace(두 실행이 섞였다)도 여기서 멈춘다(read_traces) — 러너는 이어 돌 문항을 모델을
    올린 뒤에 고르므로 그때 멈추면 모델 로드가 헛된다. 이름이 .jsonl 로 끝나는 --out(파일 경로를 준 경우)과 바로 아래에
    <조건>.jsonl 이름의 폴더가 든 폴더는 거부한다: 러너가 그 이름의 파일을 이어 쓰려다 모델을 올린 뒤에 멈춘다.
    tags(run_tags)를 주면 폴더 바로 아래 trace 의 끝난 `_run` 줄이 모두 그 값과 같아야 한다(그 칸이 없는 옛 줄도 다르다고
    본다): 다른 실행판이나 저장소로 이어 돌면 한 조건 파일에 둘이 섞인다. resume=False 면 끝난 문항이 하나라도 든 폴더를
    거부한다(이어 돌지 않는 세트 — heldout_v2·heldout_v3). make=False(--dry)면 폴더를 만들지 않는다. root 는 check_out 과 같다.
    """
    if Path(path).suffix == ".jsonl":
        raise SystemExit(f"{path}: --out 은 폴더다 — 러너가 그 안에 <조건>.jsonl 파일을 쓴다. 이름이 .jsonl 로 끝나지 "
                         "않는 폴더를 준다")
    p = check_out(path, root=root)
    qids = set(qids)
    for f in sorted(p.glob("*.jsonl")) if p.is_dir() else []:
        if not f.is_file():   # 러너가 이 이름의 조건 파일을 이어 쓰려다 모델을 올린 뒤에 멈춘다
            raise SystemExit(f"{f}: 파일이 아니다 — 러너는 폴더 바로 아래 <조건>.jsonl 파일에 trace 를 쓴다. "
                             "그 이름을 바꾸거나 다른 --out 을 쓴다")
        extra = _qids(f) - qids
        if extra:
            raise SystemExit(f"{f}: 이 러너의 문항이 아닌 qid {len(extra)}개가 있다"
                             f"(예: {', '.join(map(str, sorted(extra, key=str)[:3]))}) "
                             "— 문항 세트가 다른 러너가 쓴 폴더다. 러너마다 --out 폴더를 나눠 쓴다")
    if p.is_dir():
        runs = [r for r in read_traces(p)[0] if r.get("tool") == "_run"]   # 두 실행이 섞였으면 여기서 멈춘다
        if runs and not resume:
            raise SystemExit(f"{p}: 끝난 문항 {len(runs)}개가 이미 있다 — 이 문항 세트는 이어 돌지 않는다. 새 --out 폴더를 쓴다")
        for k, v in (tags or {}).items():
            got = sorted({repr(r.get(k)) for r in runs} - {repr(v)})
            if got:
                raise SystemExit(f"{p}: 이미 끝난 문항의 {k} 값이 {', '.join(got)} 이다(지금 {v!r}) — 이어 쓰면 한 조건 파일에 "
                                 "다른 실행판·저장소의 결과가 섞인다. 새 --out 폴더를 쓴다")
    if make:
        p.mkdir(parents=True, exist_ok=True)
    return p


def shell_arg(path: str | Path) -> str:
    """경로를 셸 명령에 그대로 붙여 넣을 수 있는 인자로 쓴다. UTF-8 이 아닌 바이트가 든 경로는 그냥 찍으면 \\udcff 같은
    여섯 글자가 되어 붙여 넣으면 다른 경로가 되므로, bash·zsh 의 $'...' 꼴로 바이트를 적는다(인쇄 가능한 ASCII 만
    그대로 둔다)."""
    s = str(path)
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return "$'" + "".join(chr(c) if 32 <= c < 127 and chr(c) not in "\\'" else f"\\x{c:02x}"
                              for c in os.fsencode(s)) + "'"
    return shlex.quote(s)


def check_items(path: str | Path, runs: list[dict], items) -> None:
    """분석 전에 멈출 때: path(read_traces 에 준 폴더나 파일)의 어느 줄에든 이 문항 세트(items)에 없는 qid 가 있거나
    (끝나지 않은 시도의 줄도 본다, all_qids), 한 조건의 끝난 `_run` 줄(runs)이 문항마다 있지 않을 때. 다른 세트의
    줄이나 부분 실행으로 계산한 수치는 그럴듯해 보여도 틀린다."""
    other = sorted(all_qids(path) - set(items), key=str)
    if other:
        raise SystemExit(f"{path}: 이 문항 세트에 없는 qid {len(other)}개가 있다(예: {', '.join(map(str, other[:3]))}) "
                         "— 다른 문항 세트의 trace 다")
    if {r.get("qid") for r in runs} != set(items):
        raise SystemExit(f"INCOMPLETE: {len(runs)}/{len(set(items))} 문항만 끝났다 — {path}. 직접 돌린 --out 폴더면 "
                         "같은 --out 으로 러너를 다시 돌려 채운다(이어 돌지 않는 heldout_v2·heldout_v3 은 새 폴더에서 처음부터)")


def done_qids(path: Path) -> set:
    """path 에서 끝난 시도(verdict 가 있는 `_run` 줄)가 있는 qid — 이어 돌 때 건너뛴다. 예외·Ctrl-C 로 끝났거나
    죽은 프로세스가 남긴 문항, `_run` 줄이 쓰다 잘린 문항, 중간 줄이 깨졌거나 빠진 문항은 다시 돈다(read_traces 가 그
    시도를 뺀다)."""
    if not path.exists():
        return set()
    return {r["qid"] for r in read_traces(path)[0] if r.get("tool") == "_run"}


def analysis_paths(arg: str | None, base: str, base_out: str, *, root: Path) -> tuple[Path, Path]:
    """분석 스크립트가 읽을 trace 폴더와 결과 JSON 경로. 상대 경로는 저장소 루트 기준이다.

    인자가 없거나 커밋된 기준선 base 와 같은 폴더면 (base, base_out): 커밋된 결과를 다시 만든다. base 자체가 다른
    폴더를 가리키는 링크면(그 위 폴더가 링크여도) 그 폴더의 결과로 커밋된 결과를 덮게 되니 멈춘다.
    경로 표기가 달라도(eval/runs/../runs, 링크) base 를 돌려주므로 결과에 적히는 trace 폴더 이름이 같다.
    다른 폴더면 결과 JSON 을 그 폴더 안에 쓴다. 그래서 그 폴더도 러너의 --out 과 같은 규칙(check_out)을 따른다.
    root 는 check_out 과 같고, 커밋된 결과를 다시 만들 때도 먼저 본다. 커밋된 결과 JSON 자체를 링크로 바꿔 둔
    체크아웃은 알아보지 못한다: 쓰면 링크 너머의 파일(커밋된 trace 라도)이 바뀐다(git status 에는 T 로 보인다).
    """
    _same_repo(root)
    b = _ROOT / base
    if b.resolve() != b:   # 기준선 폴더나 그 위 폴더가 링크면 링크 너머의 폴더가 기준선 노릇을 한다
        raise SystemExit(f"{base}: 커밋된 기준선 폴더가 다른 폴더를 가리킨다({b.resolve()}) — 커밋된 결과를 다시 "
                         "만들 수 없다(git status 로 확인하라)")
    if arg is None or (_ROOT / arg).resolve() == b.resolve():
        return b, _ROOT / base_out
    runs = check_out(arg, what="분석 결과 JSON", root=root)
    return runs, runs / Path(base_out).name


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        try:   # 아래 시험은 출력 폴더를 임시 폴더 안에 만든다. 임시 폴더부터 거부되면 시험할 수 없다
            why = _why_not(Path(d).resolve() / "probe")
        except SystemExit as e:
            why = str(e)
        if why:
            raise SystemExit(f"임시 폴더 {d} 안에는 출력 폴더를 만들 수 없다({why}) — TMPDIR 를 이 저장소와 "
                             "git 체크아웃 밖으로 두고 다시 돌린다")
        out = Path(d) / "proposed.jsonl"
        tr = Tracer(out, run_id="r1", system="proposed", backbone="m@2026-07", seed=0)

        with tr.query("qa_0001") as summary:
            with tr.step("retrieve_documents", {"query": "결핵 신고 의무"}) as rec:
                rec["output"] = {"chunks": 5}
                rec["tokens_in"] = 120
            summary.update(verdict="ANSWER", answer_confidence=0.72, cited=["doc_001#3"])

        with tr.query("qa_0002") as summary:
            try:
                with tr.step("query_structured_data", {"table": "nope"}):
                    raise ValueError("unknown table")
            except ValueError:
                pass
            summary.update(verdict="ABSTAIN", abstain_reason="OUT_OF_SCHEMA", answer_confidence=0.05)

        rows, corrupt = read_traces(out)
        assert not corrupt and len(rows) == 4, (len(rows), corrupt)

        q1 = [r for r in rows if r["qid"] == "qa_0001"]
        q2 = [r for r in rows if r["qid"] == "qa_0002"]
        assert [r["step"] for r in q1] == [1, 2], "step은 질의마다 1부터"
        assert [r["step"] for r in q2] == [1, 2], "다음 질의에서 step 재시작"
        assert q1[0]["ok"] is True and q1[0]["run_id"] == "r1"
        assert q1[-1]["tool"] == "_run" and q1[-1]["elapsed_ms"] >= 0
        assert q1[-1]["answer_confidence"] == 0.72 and q1[-1]["cited"] == ["doc_001#3"]
        assert q2[0]["ok"] is False and "unknown table" in q2[0]["error"]
        assert q2[-1]["abstain_reason"] == "OUT_OF_SCHEMA", "예외가 나도 _run 줄은 남는다"

        # 잘린 줄이 있어도 나머지는 읽힌다
        out.open("a", encoding="utf-8").write('{"qid": "qa_0003", "to')
        rows2, corrupt2 = read_traces(d)
        assert len(rows2) == 4 and len(corrupt2) == 1, (len(rows2), corrupt2)
        try:   # 없는 경로는 이유를 말하고 멈춘다
            read_traces(Path(d) / "nope")
        except SystemExit as e:
            assert "없는 경로다" in str(e), e
        else:
            raise AssertionError("없는 경로를 빈 trace 로 읽었다")

        skipped = []   # 이 기계에서 할 수 없어 건너뛴 시험 — OK 줄에 함께 적는다
        # 이어 돌기: 예외·Ctrl-C 로 끝난 문항(verdict 없는 `_run`), 죽은 프로세스가 남긴 문항(도구 줄만), `_run` 줄이 쓰다
        # 잘린 문항은 끝난 것이 아니라 다시 돈다. 다시 돈 뒤에는 끝난 시도의 줄만 읽히고, 잘린 줄은 다음 Tracer 가 닫는다
        res = Path(d) / "resume" / "proposed.jsonl"
        tr2 = Tracer(res, system="proposed")
        for exc in (RuntimeError("boom"), KeyboardInterrupt()):
            try:
                with tr2.query("q1"):
                    with tr2.step("route", {}):
                        raise exc
            except (RuntimeError, KeyboardInterrupt):
                pass
        assert json.loads(res.read_text(encoding="utf-8").split("\n")[2])["ok"] is False, "Ctrl-C 로 끊긴 호출을 ok 로 적었다"
        with res.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"system": "proposed", "qid": "q2", "step": 1, "tool": "route"}) + "\n")
            f.write('{"system": "proposed", "qid": "q3", "step": 1, "tool": "_run", "verd')
        assert done_qids(res) == set(), "끝나지 않은 문항을 끝난 것으로 셌다"
        tr2 = Tracer(res, system="proposed")
        for q in ("q1", "q2", "q3"):
            with tr2.query(q) as s:
                with tr2.step("route", {}):
                    pass
                s.update(verdict="ANSWER")
        assert done_qids(res) == {"q1", "q2", "q3"}
        rows3, corrupt3 = read_traces(res)
        assert [(r["qid"], r["step"]) for r in rows3] == [("q1", 1), ("q1", 2), ("q2", 1), ("q2", 2), ("q3", 1), ("q3", 2)], rows3
        assert len(corrupt3) == 4, corrupt3   # 예외·Ctrl-C 로 끝난 시도 둘, 죽은 시도 하나, 잘린 줄 하나
        with res.open("a", encoding="utf-8") as f:   # 같은 문항이 두 번 끝나면(두 실행이 섞였다) 고를 수 없으니 멈춘다
            f.write(json.dumps({"system": "proposed", "qid": "q1", "step": 1, "tool": "_run", "verdict": "ABSTAIN"}) + "\n")
        try:
            read_traces(res)
        except SystemExit as e:
            assert "두 실행이 섞였다" in str(e), e
        else:
            raise AssertionError("같은 문항이 두 번 끝난 trace 를 읽었다")
        try:   # 러너도 모델을 올리기 전에(out_dir) 멈춘다
            out_dir(res.parent, {"q1", "q2", "q3"}, make=False, root=_ROOT)
        except SystemExit as e:
            assert "두 실행이 섞였다" in str(e), e
        else:
            raise AssertionError("두 실행이 섞인 폴더를 출력 폴더로 받아들였다")
        res.unlink()
        # 쓰다 잘린 줄이 여러 바이트 글자(한글) 가운데서 끊겨도 읽는 쪽·이어 쓰는 쪽·출력 폴더 검사 모두 그 줄만 뺀다
        tr3 = Tracer(res, system="proposed")
        with tr3.query("q1") as s:
            s.update(verdict="ANSWER", answer="감")
        cut = json.dumps({"system": "proposed", "qid": "q2", "step": 1, "tool": "_run", "verdict": "ANSWER", "answer": "감"},
                         ensure_ascii=False).encode()
        res.write_bytes(res.read_bytes() + cut[:cut.index("감".encode()) + 1])   # '감' 의 첫 바이트 뒤에서 끊긴다
        assert done_qids(res) == {"q1"} and len(read_traces(res)[1]) == 1, read_traces(res)
        assert out_dir(res.parent, {"q1", "q2"}, make=False, root=_ROOT) == res.parent.resolve()
        assert all_qids(res.parent) == {"q1"}
        # 시도 사이의 줄이 깨졌거나(q1: 잘린 JSON, q3: 다른 시도의 UTF-8 이 아닌 조각) 빠졌으면(q2: step 2 가 없다) `_run`
        # 줄이 멀쩡해도 끝난 시도가 아니다. 그 문항은 이어 돌 때 다시 돌고, 다시 돈 시도만 읽힌다
        line = lambda q, s, t, **k: json.dumps({"system": "proposed", "qid": q, "step": s, "tool": t, **k}).encode() + b"\n"
        res.write_bytes(b"".join([
            line("q1", 1, "route"), b'{"system": "proposed", "qid": "q1", "step": 2, "tool": "query\n',
            line("q1", 3, "_run", verdict="ANSWER"),
            line("q2", 1, "route"), line("q2", 3, "_run", verdict="ANSWER"),
            line("q3", 1, "route"), cut[:cut.index("감".encode()) + 1] + b"\n", line("q3", 2, "_run", verdict="ANSWER")]))
        assert done_qids(res) == set(), f"줄을 잃은 시도를 끝난 것으로 셌다: {read_traces(res)}"
        tr4 = Tracer(res, system="proposed")
        for q in ("q1", "q2", "q3"):
            with tr4.query(q) as s:
                s.update(verdict="ANSWER")
        rows4, corrupt4 = read_traces(res)
        assert [(r["qid"], r["step"]) for r in rows4] == [("q1", 1), ("q2", 1), ("q3", 1)], rows4
        assert len(corrupt4) == 5, corrupt4   # 깨진 줄 둘, 줄을 잃은 시도 셋
        # 문항 세트 검사는 끝나지 않은 시도의 줄도 본다: 다른 세트의 줄이 끝나지 않았다고 빠지면 안 된다
        res.write_text(json.dumps({"system": "proposed", "qid": "q1", "step": 1, "tool": "_run", "verdict": "ANSWER"}) + "\n"
                       + json.dumps({"system": "proposed", "qid": "c001", "step": 1, "tool": "route"}) + "\n",
                       encoding="utf-8")
        q1_runs = [r for r in read_traces(res)[0] if r["tool"] == "_run"]
        for items_, msg in (({"q1"}, "이 문항 세트에 없는 qid"), ({"q1", "c001", "q9"}, "INCOMPLETE")):
            try:
                check_items(res.parent, q1_runs, items_)
            except SystemExit as e:
                assert msg in str(e), e
            else:
                raise AssertionError(f"check_items 가 멈추지 않았다: {msg}")
        check_items(res.parent, q1_runs + [{"qid": "c001"}], {"q1", "c001"})   # 세트가 맞고 다 끝났으면 통과
        res.unlink()
        try:   # --out 에 파일 경로(…/proposed.jsonl)를 주면 그 이름의 폴더를 만들지 않고 거부한다
            out_dir(Path(d) / "resume" / "proposed.jsonl", set(), make=False, root=_ROOT)
        except SystemExit as e:
            assert "--out 은 폴더다" in str(e), e
        else:
            raise AssertionError("이름이 .jsonl 로 끝나는 --out 을 받아들였다")
        if os.geteuid():   # 읽을 수 없는 trace 는 traceback 이 아니라 이유를 말하고 멈춘다 (root 는 권한과 무관하게 읽는다)
            (Path(d) / "resume" / "x.jsonl").write_text("{}\n", encoding="utf-8")
            (Path(d) / "resume" / "x.jsonl").chmod(0)
            try:
                read_traces(Path(d) / "resume")
            except SystemExit as e:
                assert "읽지 못했다" in str(e), e
            else:
                raise AssertionError("읽을 수 없는 trace 를 읽었다고 했다")
            (Path(d) / "resume" / "x.jsonl").chmod(0o644)
        else:
            skipped.append("읽을 수 없는 trace(root 로 실행)")

        def reason(path) -> str | None:   # 거부한 이유, 받아들이면 None
            try:
                check_out(path, root=_ROOT)
            except SystemExit as e:
                return str(e)
            return None

        def refused(path) -> bool:
            return reason(path) is not None

        # out_dir: git 체크아웃 밖의 새 폴더는 만든다. 파일은 폴더로 받지 않는다
        assert out_dir(Path(d) / "new" / "run", set(), root=_ROOT).is_dir()
        assert refused(out), "파일을 출력 폴더로 받아들였다"
        # 이미 있는 파일이 링크인 폴더는 거부한다 (이어 쓰면 링크 너머의 파일이 바뀐다)
        (Path(d) / "sym").mkdir()
        (Path(d) / "sym" / "proposed.jsonl").symlink_to(out)
        (Path(d) / "hard").mkdir()
        os.link(out, Path(d) / "hard" / "proposed.jsonl")
        assert refused(Path(d) / "sym") and refused(Path(d) / "hard"), "링크가 든 폴더를 받아들였다"
        assert not refused(Path(d) / "new"), "링크 없는 폴더를 거부했다"
        if hasattr(os, "mkfifo"):   # FIFO 는 상대가 열 때까지 읽기·쓰기가 멈춘다
            (Path(d) / "fifo").mkdir()
            os.mkfifo(Path(d) / "fifo" / "proposed.jsonl")
            assert refused(Path(d) / "fifo"), "FIFO 가 든 폴더를 받아들였다"
        else:
            skipped.append("FIFO 가 든 폴더(os.mkfifo 가 없다)")
        if os.geteuid():   # 읽을 수 없는 폴더(쓰기·실행만 됨)는 링크를 볼 수 없으니 거부한다 (root 는 권한과 무관하게 읽는다)
            (Path(d) / "sym").chmod(0o333)
            try:
                assert refused(Path(d) / "sym"), "읽을 수 없는 폴더를 받아들였다"
            finally:
                (Path(d) / "sym").chmod(0o755)
        else:
            skipped.append("읽을 수 없는 폴더(root 로 실행 — 권한으로 막을 수 없다)")

        # out_dir: 폴더 아래 trace 의 qid 가 이 러너의 문항이 아니면 거부한다(파일 이름이 달라도, 도구 줄만 있어도)
        items = Path(d) / "items"
        items.mkdir()
        (items / "proposed.jsonl").write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        assert done_qids(items / "proposed.jsonl") == {"qa_0001", "qa_0002"}
        u = Path(d) / "u2028.jsonl"   # JSON 문자열 안의 U+2028 은 줄바꿈이 아니다
        u.write_text(json.dumps({"qid": "qa_0001", "step": 1, "tool": "_run", "verdict": "ANSWER", "answer": "a\u2028b"},
                                ensure_ascii=False) + "\n", encoding="utf-8")
        assert done_qids(u) == {"qa_0001"}
        # 러너가 찍는 분석 명령의 폴더 인자: UTF-8 이 아닌 바이트는 $'\xff' 꼴로 적어 붙여 넣으면 같은 경로가 된다
        assert shell_arg(Path("/a b")) == "'/a b'", "셸 인자를 따옴표로 감싸지 않았다"
        assert shell_arg(os.fsdecode(b"/x\xff'")) == "$'/x\\xff\\x27'", "UTF-8 이 아닌 바이트가 든 경로를 붙여 넣을 수 없게 적었다"
        assert out_dir(items, {"qa_0001", "qa_0002"}, root=_ROOT) == items.resolve()
        for name, row in (("proposed.jsonl", {"qid": "c001", "step": 1, "tool": "route"}),
                          ("g5_none.jsonl", {"qid": "h001", "tool": "_run"}),
                          ("no_abstain.jsonl", {"qid": "c002", "output": "a\u2028b"})):   # U+2028 은 JSON 문자열 안의 글자다
            other = Path(d) / f"items_{name}"
            other.mkdir()
            (other / name).write_text(out.read_text(encoding="utf-8") + "\n" + json.dumps(row, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
            try:
                out_dir(other, {"qa_0001", "qa_0002"}, make=False, root=_ROOT)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"다른 문항 세트의 trace 가 든 폴더를 받아들였다: {name}")

        # 하위 폴더(이름이 .jsonl 로 끝나도)는 읽지 않는다: 그 안의 다른 실행은 분석에도 문항 세트 검사에도 들어가지
        # 않는다. 그 안으로는 아무것도 쓰지 않으니 그 안의 링크도 따지지 않는다. 이름이 .jsonl 로 끝나는 하위 폴더는
        # 러너가 쓸 조건 파일 자리를 막으므로(이어 쓰려다 모델을 올린 뒤에 멈춘다) out_dir 가 거부한다
        for sub, qid in (("sub", "c003"), ("old.jsonl", "c004")):
            (items / sub).mkdir()
            (items / sub / "proposed.jsonl").write_text(
                json.dumps({"qid": qid, "step": 1, "tool": "_run", "verdict": "ANSWER"}) + "\n", encoding="utf-8")
        (items / "sub" / "latest").symlink_to(items / "sub" / "proposed.jsonl")
        assert not {"c003", "c004"} & {r.get("qid") for r in read_traces(items)[0]}, "read_traces 가 하위 폴더를 읽었다"
        assert not refused(items), "하위 폴더 안의 링크 때문에 폴더를 거부했다"
        try:
            out_dir(items, {"qa_0001", "qa_0002"}, make=False, root=_ROOT)
        except SystemExit as e:
            assert "파일이 아니다" in str(e), e
        else:
            raise AssertionError("조건 파일 이름의 폴더가 든 출력 폴더를 받아들였다")
        (items / "old.jsonl").rename(items / "old")
        assert out_dir(items, {"qa_0001", "qa_0002"}, make=False, root=_ROOT) == items.resolve()

        # 이어 돌기: 끝난 `_run` 줄의 실행판·저장소(run_tags)가 지금과 다르면(그 칸이 없는 옛 줄도) 거부한다. 이어 돌지 않는
        # 세트(resume=False)는 끝난 문항이 든 폴더를 거부한다
        tg = Path(d) / "tags"
        tg.mkdir()
        (tg / "proposed.jsonl").write_text(json.dumps({"qid": "qa_0001", "step": 1, "tool": "_run", "verdict": "ANSWER",
                                                       "engine": "graph", "data": "data"}) + "\n", encoding="utf-8")
        same = {"engine": "graph", "data": "data"}
        assert out_dir(tg, {"qa_0001"}, make=False, root=_ROOT, tags=same) == tg.resolve()
        for bad in ({**same, "engine": "loop"}, {**same, "data": "data_v2"}, {**same, "new_field": "x"}):
            try:
                out_dir(tg, {"qa_0001"}, make=False, root=_ROOT, tags=bad)
            except SystemExit as e:
                assert "새 --out 폴더" in str(e), e
            else:
                raise AssertionError(f"실행판·저장소가 다른 trace 에 이어 쓰게 했다: {bad}")
        try:
            out_dir(tg, {"qa_0001"}, make=False, root=_ROOT, tags=same, resume=False)
        except SystemExit as e:
            assert "이어 돌지 않는다" in str(e), e
        else:
            raise AssertionError("이어 돌지 않는 세트의 끝난 문항이 든 폴더를 받아들였다")
        assert out_dir(Path(d) / "new" / "fresh", set(), make=False, root=_ROOT, resume=False).name == "fresh"
        assert set(run_tags("loop")) == {"engine", "data"} and run_tags("loop")["engine"] == "loop"

        # 이 저장소 안: 커밋된 기준선 폴더·그 안의 폴더·그것을 담은 폴더와 eval/out 밖은 거부하고, eval/out 아래는 받는다
        for bad in ("eval/runs", "eval/runs/new_run", "eval/go_no_go/runs_v1/x", "eval/go_no_go", "eval", "src", ".", ".."):
            assert refused(bad), f"기준선 쪽 폴더를 받아들였다: {bad}"
        runs, js = analysis_paths("eval/runs/../runs", "eval/runs", "eval/trigger_ablation.json", root=_ROOT)   # git 없이
        assert (runs, js) == (_ROOT / "eval/runs", _ROOT / "eval/trigger_ablation.json"), "기준선의 다른 표기"
        fresh = f"eval/out/{Path(d).name}"   # 아직 없는 이름 — 사용자가 eval/out 에 둔 것과 겹치지 않는다
        try:
            why = _why_not((_ROOT / fresh).resolve())
        except SystemExit as e:   # 이 체크아웃이나 그것을 담은 체크아웃의 커밋을 확인할 수 없다(git 이 없는 등)
            skipped.append(f"eval/out 을 받는지({e})")
        else:
            if why and "— 체크아웃 " in why and not why.endswith(f"— 체크아웃 {_ROOT}"):   # 바깥 체크아웃의 커밋(문서의 규칙)
                skipped.append(f"eval/out 을 받는지(바깥 체크아웃이 거부한다: {why})")
            else:
                assert why is None, f"추적되지 않는 eval/out 아래를 거부했다: {why}"
                assert analysis_paths(fresh, "eval/runs", "eval/a.json", root=_ROOT)[1] == (_ROOT / fresh / "a.json").resolve()
        # 부르는 스크립트의 저장소가 rca 를 불러온 저장소와 다르면 경로·기준선이 그 저장소를 따라가니 멈춘다
        for name, call in (("check_out", lambda: check_out("eval/out/x", root=Path(d))),
                           ("out_dir", lambda: out_dir("eval/out/x", set(), make=False, root=Path(d))),
                           ("analysis_paths", lambda: analysis_paths(None, "eval/runs", "eval/a.json", root=Path(d)))):
            try:
                call()
            except SystemExit as e:
                assert "저장소" in str(e) and "다르다" in str(e), e
            else:
                raise AssertionError(f"스크립트의 저장소와 rca 를 불러온 저장소가 다를 때 받아들였다: {name}")

        # git 저장소 규칙은 임시 저장소로 본다. 사용자의 전역 git 설정(전역 무시 목록 등)이 끼지 않게 HOME 을 바꿔 둔다
        import hashlib
        import shutil
        if shutil.which("git") and _git_version() >= (2, 12):
            saved_env = {k: os.environ.get(k) for k in ("HOME", "XDG_CONFIG_HOME", "GIT_DIR", "GIT_INDEX_FILE")}
            os.environ["HOME"] = os.environ["XDG_CONFIG_HOME"] = str(Path(d).resolve())
            try:
                def ok(top, *args) -> str:
                    r = _git(top, *args)
                    assert not r.returncode, f"git {' '.join(args)}: {os.fsdecode(r.stderr).strip()}"
                    return os.fsdecode(r.stdout).strip()

                outer = Path(d).resolve() / "outer"
                for sub, name in (("runs", "a.jsonl"), ("staged", "a.jsonl"), ("dot", ".jsonl")):
                    (outer / sub).mkdir(parents=True)
                    (outer / sub / name).write_text("{}\n", encoding="utf-8")
                ok(outer, "init", "-q")
                ok(outer, "add", "-f", "runs/a.jsonl", "dot/.jsonl")
                tree = ok(outer, "write-tree")
                commit = ok(outer, "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", "-m", "t", tree)
                ok(outer, "update-ref", "HEAD", commit)
                ok(outer, "add", "-f", "staged/a.jsonl")   # 커밋하지 않고 색인에만 있는 파일
                assert refused(outer / "runs") and refused(outer / "runs" / "new"), "커밋된 trace 폴더나 그 안의 폴더를 받아들였다"
                assert refused(outer / "dot" / "new"), "이름이 .jsonl 뿐인 커밋된 trace 가 든 폴더 안을 받아들였다"
                assert refused(outer / "staged"), "색인에만 있는 trace 폴더를 받아들였다"
                assert not refused(outer / "new"), "체크아웃 안의 커밋되지 않은 폴더를 거부했다"
                # 물려받은 GIT_DIR 가 빈 저장소를 가리켜도 커밋된 폴더를, GIT_INDEX_FILE 이 없는 색인을 가리켜도 색인에만
                # 있는 폴더를 거부한다
                ok(Path(d), "init", "-q", "empty")
                for var, val, sub in (("GIT_DIR", Path(d) / "empty" / ".git", "runs"),
                                      ("GIT_INDEX_FILE", Path(d) / "no-index", "staged")):
                    os.environ[var] = str(val)
                    assert refused(outer / sub), f"물려받은 {var} 때문에 git 이 아는 폴더를 받아들였다"
                    del os.environ[var]
                # 커밋된 trace 폴더 안에 저장소를 새로 만들어도 바깥 체크아웃의 커밋으로 거부한다
                ok(outer / "runs", "init", "-q")
                assert refused(outer / "runs") and refused(outer / "runs" / "new"), "안쪽 저장소가 바깥 기준선을 가렸다"
                shutil.rmtree(outer / "runs" / ".git")
                # 색인 파일이 없으면 HEAD 로 보고, HEAD 의 파일 목록을 읽지 못하면 멈춘다
                (outer / ".git" / "index").unlink()
                assert refused(outer / "runs"), "색인 파일이 없을 때 HEAD 에 커밋된 폴더를 받아들였다"
                obj = outer / ".git" / "objects" / tree[:2] / tree[2:]
                obj.rename(outer / "tree-object")
                assert refused(outer / "runs"), "HEAD 의 트리를 읽지 못할 때 커밋된 폴더를 받아들였다"
                (outer / "tree-object").rename(obj)   # 아래 시험이 이 실패에 가려지지 않게 되돌린다
                # 브랜치 ref 를 잃거나 ref 가 비면 git 은 커밋이 없는 저장소와 같은 답(HEAD 확인 실패)을 낸다. reflog 나 객체
                # 저장소에 커밋이 남았거나, 무엇을 읽지 못했거나, ref 를 읽지 못하면 커밋이 없는 저장소로 보지 않는다(지금은
                # 색인도 없다). ref 가 커밋이 아닌 객체(빈 트리)를 가리키면 ls-tree 가 빈 목록을 내므로 reflog 가 없어도 멈춘다
                empty = ok(outer, "hash-object", "-t", "tree", os.devnull)   # 빈 트리와 그 커밋
                fake = ok(outer, "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", "-m", "r", empty)
                ref, logs = outer / ".git" / ok(outer, "symbolic-ref", "HEAD"), outer / ".git" / "logs"
                if ref.is_file() and (logs / "HEAD").is_file():
                    head = ref.read_bytes()
                    ref.unlink()
                    assert refused(outer / "runs"), "브랜치 ref 를 잃었을 때 reflog 에 커밋이 남은 폴더를 받아들였다"
                    ok(outer, "update-ref", "refs/tags/HEAD", fake)   # 브랜치가 없으면 git 은 이름 'HEAD' 를 이 태그로 푼다
                    assert refused(outer / "runs"), "브랜치를 잃었을 때 이름이 HEAD 인 태그의 커밋으로 보았다"
                    ok(outer, "update-ref", "-d", "refs/tags/HEAD")
                    if os.geteuid():   # (root 는 권한과 무관하게 읽는다)
                        logs.chmod(0)   # reflog 폴더를 읽지 못하면 git 은 경고만 내고 빈 답을 낸다
                        try:
                            assert refused(outer / "runs"), "reflog 를 읽을 수 없을 때 브랜치 ref 를 잃은 폴더를 받아들였다"
                        finally:
                            logs.chmod(0o755)
                        reflogs = [f for f in logs.rglob("*") if f.is_file()]   # reflog 파일만 읽지 못하면 아무 말이 없다
                        try:
                            for f in reflogs:
                                f.chmod(0)
                            assert refused(outer / "runs"), "reflog 파일을 읽을 수 없을 때 커밋 객체가 남은 폴더를 받아들였다"
                        finally:
                            for f in reflogs:
                                f.chmod(0o644)
                    else:
                        skipped.append("읽을 수 없는 reflog(root 로 실행)")
                    ref.write_bytes(b"")
                    assert refused(outer / "runs"), "브랜치 ref 가 비었을 때 커밋된 폴더를 받아들였다"
                    logs.rename(outer / ".git" / "logs-off")
                    ref.write_bytes(ok(outer, "hash-object", "-t", "tree", os.devnull).encode() + b"\n")
                    assert refused(outer / "runs"), "브랜치 ref 가 커밋이 아닌 객체를 가리킬 때 커밋된 폴더를 받아들였다"
                    (outer / ".git" / "logs-off").rename(logs)
                    ref.write_bytes(head)
                else:
                    skipped.append("잃은 브랜치 ref(ref 가 파일로 저장되지 않거나 reflog 가 없다)")
                # replace ref 로 HEAD 의 커밋을 빈 트리의 커밋으로 바꿔 보여도 원래 커밋의 파일로 본다 (색인은 아직 없다)
                ok(outer, "replace", commit, fake)
                assert refused(outer / "runs"), "replace ref 가 HEAD 의 커밋을 가렸을 때 커밋된 폴더를 받아들였다"
                ok(outer, "replace", "-d", commit)
                # git 이 체크아웃으로 읽지 않는 .git(빈 폴더) 아래는 무엇이 커밋됐는지 모르니 거부한다
                (outer / "copy" / ".git").mkdir(parents=True)
                assert refused(outer / "copy" / "x"), "git 이 체크아웃으로 읽지 않는 .git 아래를 받아들였다"
                # 이름이 공백으로 끝나는 체크아웃도 제 이름으로 알아본다
                ok(Path(d), "init", "-q", "sp ")
                assert not refused(Path(d).resolve() / "sp " / "new"), "이름이 공백으로 끝나는 체크아웃을 거부했다"
                # git 2.12 미만은 HEAD 를 읽지 못하니(show-ref) 커밋이 없는 체크아웃으로 잘못 보지 않고 이유를 밝혀 멈춘다
                saved_version, _git_version = _git_version, lambda: (2, 11)
                try:
                    why = reason(Path(d).resolve() / "sp " / "new") or ""
                finally:
                    _git_version = saved_version
                assert "git 2.11 의 show-ref" in why, f"git 2.12 미만에서 HEAD 를 읽지 못한 체크아웃의 폴더를 이유 없이 판단했다: {why}"
                # git 설정 경고(어느 명령에나 붙는 줄)는 커밋이 없는 저장소를 판단하는 데 쓰지 않는다
                (Path(d).resolve() / ".gitconfig").write_text("[core]\n\tfsyncObjectFiles = true\n", encoding="utf-8")
                try:
                    ok(Path(d), "init", "-q", "warn")
                    warn = Path(d).resolve() / "warn" / "new"
                    if _git(warn.parent, "rev-parse", "--show-toplevel").stderr:   # git 2.36 부터 이 설정에 경고한다
                        assert not refused(warn), "git 설정 경고 때문에 커밋이 없는 저장소의 폴더를 거부했다"
                    else:
                        skipped.append("git 설정 경고(이 git 은 경고를 내지 않는다)")
                finally:
                    (Path(d).resolve() / ".gitconfig").unlink()
                # 객체가 pack 에 있을 때 pack 의 파일을 읽지 못하면 git 은 말없이 건너뛰거나(.idx) '<id> missing' 만 낸다
                pk = Path(d).resolve() / "packed"
                (pk / "runs").mkdir(parents=True)
                (pk / "runs" / "a.jsonl").write_text("{}\n", encoding="utf-8")
                ok(pk, "init", "-q")
                ok(pk, "add", "-f", "runs/a.jsonl")
                ok(pk, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "t")
                ok(pk, "repack", "-a", "-d", "-q")
                ok(pk, "update-ref", "-d", ok(pk, "symbolic-ref", "HEAD"))
                ok(pk, "reflog", "expire", "--expire=all", "--all")
                (pk / ".git" / "index").unlink()
                if os.geteuid():
                    for f in sorted((pk / ".git" / "objects" / "pack").iterdir()):   # .idx·.pack 등
                        mode = f.stat().st_mode
                        f.chmod(0)
                        try:
                            assert refused(pk / "runs"), (f"pack 의 {f.suffix} 파일을 읽을 수 없을 때 "
                                                          "ref 를 잃은 폴더를 받아들였다")
                        finally:
                            f.chmod(mode)
                    folder = pk / ".git" / "objects" / "pack"
                    folder.chmod(0o400)   # 목록은 읽혀도 안의 파일은 열 수 없다
                    try:
                        assert refused(pk / "runs"), "pack 폴더를 지나갈 수 없을 때 ref 를 잃은 폴더를 받아들였다"
                    finally:
                        folder.chmod(0o755)
                else:
                    skipped.append("읽을 수 없는 pack(root 로 실행)")
                idx = next((pk / ".git" / "objects" / "pack").glob("*.idx"))
                idx.rename(pk / "idx-off")   # 색인이 없는 pack 은 git 이 말없이 건너뛴다
                assert refused(pk / "runs"), "pack 의 색인(.idx)이 없을 때 ref 를 잃은 폴더를 받아들였다"
                (pk / "idx-off").rename(idx)
                # 다른 pack 의 색인이 붙어도 git 은 그 색인에 적힌 객체만 찾으므로 pack 을 열지 않고 말없이 건너뛴다
                hdr = b"PACK" + (2).to_bytes(4, "big") + (0).to_bytes(4, "big")   # 객체가 없는 pack
                fmt = "sha256" if ok(pk, "rev-parse", "--show-object-format") == "sha256" else "sha1"   # 2.29 미만은 옵션을 그대로 찍는다
                (pk / "empty.pack").write_bytes(hdr + hashlib.new(fmt, hdr).digest())
                idx.rename(pk / "idx-off")
                ok(pk, "index-pack", "-o", str(idx), str(pk / "empty.pack"))
                assert refused(pk / "runs"), "pack 에 다른 pack 의 색인이 붙었을 때 ref 를 잃은 폴더를 받아들였다"
                idx.unlink()
                (pk / "idx-off").rename(idx)
                assert refused(pk / "runs"), "ref·reflog·색인을 잃었을 때 pack 에 커밋 객체가 남은 폴더를 받아들였다"
                # 커밋 객체가 하나도 없어도 ref 가 없는 객체를 가리키면(커밋을 잃은 저장소) 무엇이 커밋됐는지 모르니 멈춘다
                ok(Path(d), "init", "-q", "lost")
                heads = Path(d) / "lost" / ".git" / "refs" / "heads"
                if heads.is_dir():
                    n = 64 if ok(Path(d) / "lost", "rev-parse", "--show-object-format") == "sha256" else 40   # 2.29 미만은 옵션을 그대로 찍는다
                    (heads / "x").write_text(("0123456789abcdef" * 4)[:n] + "\n", encoding="utf-8")
                    assert refused(Path(d).resolve() / "lost" / "new"), "ref 가 없는 커밋을 가리키는 저장소의 폴더를 받아들였다"
                else:
                    skipped.append("커밋을 잃은 저장소(ref 가 파일로 저장되지 않는다)")
                # 빌려 쓰는 객체 폴더(alternates)는 확인하지 않으니 멈춘다. 열지 못하면 git 은 오류 줄만 내고 그 폴더 없이
                # 답하며, git 2.56 은 그 줄을 저장소를 여는 모든 명령에 붙여 설정 경고처럼 보인다
                ok(Path(d), "init", "-q", "borrow")
                borrow = Path(d).resolve() / "borrow"
                alternates = borrow / ".git" / "objects" / "info" / "alternates"
                alternates.write_bytes(os.fsencode(Path(d) / "no-objects") + b"\n")   # 임시 폴더 경로가 UTF-8 이 아니어도
                assert refused(borrow / "new"), "빌려 쓰는 객체 폴더를 열 수 없을 때 커밋이 없는 저장소로 보았다"
                (Path(d) / "no-objects").mkdir()   # 열 수 있어도 그 안은 확인하지 않는다
                assert refused(borrow / "new"), "빌려 쓰는 객체 폴더를 확인하지 않고 커밋이 없는 저장소로 보았다"
                # git 2.54 부터 ref·reflog·HEAD 를 바깥 폴더에 둘 수 있다(extensions.refStorage = files://<폴더>). 그 폴더는
                # 걷지 않으니 커밋이 없는 저장소도 멈춘다. 만드는 길(GIT_REFERENCE_BACKEND)을 모르는 git 은 보통 저장소를 만든다
                (Path(d) / "ext-refs").mkdir()
                r = subprocess.run(["git", "-C", d, "init", "-q", "extref"], capture_output=True,
                                   env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
                                   | {"GIT_REFERENCE_BACKEND": f"files://{Path(d).resolve() / 'ext-refs'}"})
                assert not r.returncode, f"git init 실패: {os.fsdecode(r.stderr).strip()}"
                if (Path(d) / "ext-refs" / "HEAD").exists():   # git 이 바깥 폴더에 ref 를 두었다
                    assert refused(Path(d).resolve() / "extref" / "new"), \
                        "ref 를 둔 바깥 폴더를 확인하지 않고 커밋이 없는 저장소로 보았다"
                else:
                    skipped.append("ref 를 바깥 폴더에 둔 저장소(이 git 은 GIT_REFERENCE_BACKEND 를 모른다)")
                # git 은 extensions.refStorage 를 저장소 제 설정 파일에서만 읽으니 전역 설정의 값으로는 멈추지 않는다
                (Path(d).resolve() / ".gitconfig").write_text("[extensions]\n\trefStorage = files:///nowhere\n", encoding="utf-8")
                try:
                    assert not refused(Path(d).resolve() / "sp " / "new"), "전역 설정의 extensions.refStorage 로 거부했다"
                finally:
                    (Path(d).resolve() / ".gitconfig").unlink()
                # git config 가 실패하면 extensions.refStorage 를 모르니 멈춘다
                saved_git, _git = _git, lambda top, *a: (subprocess.CompletedProcess(a, 3, b"", b"x") if a[:1] == ("config",)
                                                         else saved_git(top, *a))
                try:
                    why = reason(Path(d).resolve() / "sp " / "new") or ""
                finally:
                    _git = saved_git
                assert "git config 실패" in why, f"git config 가 실패했는데 커밋이 없는 저장소로 보았다: {why}"
                # ref·reflog·객체 폴더 안의 폴더 링크는 따라가지 않으므로(고리면 끝없이 돈다) 그 너머를 확인하지 못한다
                ok(Path(d), "init", "-q", "linked")
                linked = Path(d).resolve() / "linked"
                (linked / ".git" / "logs").mkdir(exist_ok=True)
                (linked / ".git" / "logs" / "x").symlink_to(Path(d).resolve() / "linked" / "new-target")
                (linked / "new-target").mkdir()
                assert refused(linked / "new"), "ref·reflog·객체 폴더 안의 폴더 링크 너머를 확인하지 않고 받아들였다"
                def lone(name: str, *init: str) -> Path:   # 커밋 하나와 색인 없는 저장소
                    r = Path(d).resolve() / name
                    (r / "runs").mkdir(parents=True)
                    (r / "runs" / "a.jsonl").write_text("{}\n", encoding="utf-8")
                    ok(r, "init", "-q", *init)
                    ok(r, "add", "-f", "runs/a.jsonl")
                    ok(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "t")
                    (r / ".git" / "index").unlink()
                    return r

                rt = not _git(Path(d), "init", "-q", "--ref-format=reftable", str(Path(d) / "g-probe")).returncode
                # reftable 저장소는 HEAD 를 HEAD 파일이 아니라 표에 적는다. 그 기록을 잃으면 git 은 이름 'HEAD' 를
                # 이름이 HEAD 인 태그로 푼다
                if rt:
                    r = lone("rt-head", "--ref-format=reftable")
                    tag = ok(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", "-m", "e", empty)
                    ok(r, "update-ref", "refs/tags/HEAD", tag)
                    ok(r, "update-ref", "--no-deref", "-d", "HEAD")
                    assert refused(r / "runs"), "reftable 저장소에서 HEAD 기록을 잃었을 때 이름이 HEAD 인 태그의 커밋으로 보았다"
                else:
                    skipped.append("HEAD 기록을 잃은 reftable 저장소(git 이 reftable 을 모른다)")
                # 커밋 객체가 남지 않으면 ref·reflog 만이 커밋을 안다. 그 파일이나 폴더를 읽지 못해도 git 은 말이 없으니
                # (refs/heads 폴더, reflog 파일, 다른 worktree 의 reflog, reftable 목록) 걷기만이 그것을 안다. ref·reflog 가
                # 없을 때 커밋 객체의 폴더를 읽지 못하면 git 은 오류 줄 하나만 낸다
                if os.geteuid():   # (root 는 권한과 무관하게 읽는다)
                    def drop(r: Path) -> None:   # 커밋 객체(낱개 파일)를 지운다
                        c = ok(r, "rev-parse", "HEAD")
                        (r / ".git" / "objects" / c[:2] / c[2:]).unlink()

                    def hidden(r: Path, files: list[Path], msg: str) -> None:
                        for f in files:
                            f.chmod(0)
                        try:
                            assert refused(r / "runs"), msg
                        finally:
                            for f in files:
                                f.chmod(0o755 if f.is_dir() else 0o644)

                    r = lone("g-obj")
                    c = ok(r, "rev-parse", "HEAD")
                    ok(r, "update-ref", "-d", ok(r, "symbolic-ref", "HEAD"))
                    ok(r, "reflog", "expire", "--expire=all", "--all")
                    hidden(r, [r / ".git" / "objects" / c[:2]], "커밋 객체를 읽을 수 없을 때 ref·reflog 를 잃은 폴더를 받아들였다")
                    r = lone("g-refs")
                    if (r / ".git" / "logs").is_dir() and (r / ".git" / "refs" / "heads").is_dir():
                        drop(r)
                        shutil.rmtree(r / ".git" / "logs")   # reflog 가 없는 커밋을 가리키면 git 이 경고한다
                        hidden(r, [r / ".git" / "refs" / "heads"], "커밋 객체가 없고 refs/heads 폴더를 읽을 수 없을 때 받아들였다")
                        r = lone("g-logs")
                        drop(r)
                        (r / ".git" / ok(r, "symbolic-ref", "HEAD")).unlink()   # 브랜치 ref 를 잃었다
                        hidden(r, [f for f in (r / ".git" / "logs").rglob("*") if f.is_file()],
                               "커밋 객체가 없고 reflog 파일을 읽을 수 없을 때 받아들였다")
                        r = lone("g-wt")
                        wt = ok(r, "symbolic-ref", "--short", "HEAD") + "-wt"   # 기본 브랜치 이름(init.defaultBranch)과 겹치지 않게
                        ok(r, "worktree", "add", "-b", wt, str(Path(d).resolve() / "g-wt2"))   # -q 는 git 2.19 부터
                        drop(r)
                        (r / ".git" / ok(r, "symbolic-ref", "HEAD")).unlink()
                        (r / ".git" / "refs" / "heads" / wt).unlink()
                        shutil.rmtree(r / ".git" / "logs")
                        hidden(r, list((r / ".git" / "worktrees").glob("*/logs/HEAD")),
                               "커밋 객체가 없고 다른 worktree 의 reflog 를 읽을 수 없을 때 받아들였다")
                    else:
                        skipped.append("커밋 객체가 없을 때 읽을 수 없는 refs/heads·reflog(ref 가 파일로 저장되지 않거나 "
                                       "reflog 가 없다)")
                    if rt:
                        r = lone("g-rt", "--ref-format=reftable")
                        drop(r)
                        hidden(r, [r / ".git" / "reftable" / "tables.list"],
                               "커밋 객체가 없고 reftable 목록을 읽을 수 없을 때 받아들였다")
                    else:
                        skipped.append("읽을 수 없는 reftable 목록(git 이 reftable 을 모른다)")
                else:
                    skipped.append("커밋 객체가 없을 때 읽을 수 없는 ref·reflog·reftable(root 로 실행)")
                # 부분 복제본(partial clone)이 받아 오지 않은 HEAD 의 트리를 원격에서 받아 와 확인하지 않는다
                if _git_version() >= (2, 44):
                    src = Path(d).resolve() / "pc-src"
                    (src / "runs").mkdir(parents=True)
                    (src / "runs" / "a.jsonl").write_text("{}\n", encoding="utf-8")
                    ok(src, "init", "-q")
                    ok(src, "add", "-f", "runs/a.jsonl")
                    ok(src, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "t")
                    ok(src, "config", "uploadpack.allowFilter", "true")
                    pc = Path(d).resolve() / "pc"
                    ok(Path(d), "clone", "-q", "--filter=tree:0", "--no-checkout", src.as_uri(), str(pc))
                    packs = sorted((pc / ".git" / "objects" / "pack").iterdir())
                    assert refused(pc / "x"), "부분 복제본에서 HEAD 의 트리를 받아 와 확인했다"
                    assert sorted((pc / ".git" / "objects" / "pack").iterdir()) == packs, "폴더를 확인하다가 객체를 받아 왔다"
                else:
                    skipped.append("부분 복제본에서 객체를 받아 오지 않는지(git 2.44 미만)")
                # .git 안의 FIFO 를 git 이 열면 끝없이 기다린다. 커밋이 없는 저장소는 걷기가 먼저 거부하고, 커밋이 있는
                # 저장소는 _GIT_TIMEOUT 뒤에 멈춘다 (시험에서는 3초). 커밋이 없는 저장소의 FIFO 는 git 이 시작할 때는 열지
                # 않고 걷기 뒤의 cat-file 이 여는 multi-pack-index 자리에 둔다: git 2.56 은 저장소를 여는 명령마다 시작할 때
                # alternates 를 열어 걷기 전에 멈추고, reflog 자리의 FIFO 는 git 이 말없이 건너뛰어 순서를 시험하지 못한다
                if hasattr(os, "mkfifo"):
                    saved_timeout, _GIT_TIMEOUT = _GIT_TIMEOUT, 3
                    try:
                        ok(Path(d), "init", "-q", "ff-none")
                        os.mkfifo(Path(d) / "ff-none" / ".git" / "objects" / "pack" / "multi-pack-index")
                        why = reason(Path(d).resolve() / "ff-none" / "new") or ""
                        assert "보통 파일이 아니다" in why, f"객체 폴더 안의 FIFO 를 걷기에서 거부하지 않았다: {why}"
                        r = Path(d).resolve() / "ff-commit"
                        ok(Path(d), "init", "-q", "ff-commit")
                        ok(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "t")
                        os.mkfifo(r / ".git" / "objects" / "info" / "alternates")
                        why = reason(r / "new") or ""
                        assert "3초 안에 끝나지 않았다" in why, f"git 이 FIFO 를 열다 멈췄을 때 끊지 않았다: {why}"
                    finally:
                        _GIT_TIMEOUT = saved_timeout
                else:
                    skipped.append(".git 안의 FIFO(os.mkfifo 가 없다)")
                # .git 이 끊긴 링크여도 체크아웃 표시로 본다. git 이 그 폴더를 체크아웃으로 읽지 못하니 거부한다
                (Path(d) / "dang").mkdir()
                (Path(d) / "dang" / ".git").symlink_to(Path(d) / "gone")
                assert refused(Path(d).resolve() / "dang" / "runs"), "끊긴 링크인 .git 아래를 받아들였다"
            finally:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        else:
            skipped.append("git 저장소 규칙(git 이 없거나 2.12 미만이다 — 2.12 미만이면 체크아웃 안의 폴더를 모두 거부한다)")

        # 이 저장소 안에서는 .git 이 있든 없든(zip 사본 등) eval/out 아래만 받고, 거기서도 링크는 거부한다
        saved, _ROOT = _ROOT, Path(d).resolve() / "copy"
        try:
            assert refused(_ROOT / "eval/runs"), "사본에서 eval/out 밖을 받아들였다"
            assert not refused(_ROOT / "eval/out/x"), "사본에서 eval/out 아래를 거부했다"
            (_ROOT / "eval/out/x").mkdir(parents=True)
            (_ROOT / "eval/out/x/proposed.jsonl").symlink_to(out)
            assert refused(_ROOT / "eval/out/x"), "사본에서 링크가 든 eval/out 폴더를 받아들였다"
            # 기준선 폴더를 다른 폴더로 가리키게 바꾼 체크아웃: 그 폴더를 분석해도 커밋된 결과 경로를 주지 않는다
            (_ROOT / "eval/out/new").mkdir(parents=True)
            (_ROOT / "eval/runs").symlink_to("out/new")
            for arg in (None, "eval/out/new"):
                try:
                    analysis_paths(arg, "eval/runs", "eval/a.json", root=_ROOT)
                except SystemExit as e:
                    assert "가리킨다" in str(e), e
                else:
                    raise AssertionError(f"기준선 폴더가 링크일 때 커밋된 결과 경로를 돌려주었다: {arg}")
        finally:
            _ROOT = saved
        print("trace.py self-check OK" + (" — 건너뜀: " + "; ".join(skipped) if skipped else ""))
