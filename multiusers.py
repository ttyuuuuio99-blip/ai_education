"""멀티유저 Supabase RAG Streamlit 앱 (public.user 로그인, 세션/메시지/벡터 user_id 분리).

DB: `multi-session-ref.sql` 적용 후 같은 폴더의 `multiusers_schema.sql`을 Supabase SQL Editor에서 실행하세요.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# 경로 및 상수
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

EMBED_DIM = 1536
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
VECTOR_BATCH = 10
CHATBOT_DISPLAY_NAME = "재정경제부 RAG 챗봇"


def apply_config_from_env_and_secrets() -> None:
    """우선순위: st.secrets → .env / os.environ."""
    load_dotenv(dotenv_path=ENV_PATH)
    try:
        sec = st.secrets
    except (FileNotFoundError, RuntimeError, AttributeError):
        return
    for key in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "OPENAI_API_KEY"):
        try:
            val = sec[key]
        except Exception:
            continue
        if val is not None and str(val).strip():
            os.environ[key] = str(val).strip()


# ---------------------------------------------------------------------------
# 로깅
# ---------------------------------------------------------------------------
def _setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
    log_path = LOG_DIR / log_name

    root = logging.getLogger()
    if not root.handlers:
        root.setLevel(logging.WARNING)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        ch.setFormatter(fmt)
        root.addHandler(fh)
        root.addHandler(ch)

    for name in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def hash_password(plain: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt.encode("ascii"), 390000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(plain: str, stored: str) -> bool:
    try:
        parts = stored.split("$", 2)
        if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
            return False
        _, salt, hexkey = parts
        dk = hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt.encode("ascii"), 390000)
        return secrets.compare_digest(dk.hex(), hexkey)
    except Exception:  # noqa: BLE001
        return False


def env_status() -> tuple[bool, list[str]]:
    missing: list[str] = []
    if not os.getenv("OPENAI_API_KEY", "").strip():
        missing.append("OPENAI_API_KEY")
    if not os.getenv("SUPABASE_URL", "").strip():
        missing.append("SUPABASE_URL")
    if not os.getenv("SUPABASE_ANON_KEY", "").strip():
        missing.append("SUPABASE_ANON_KEY")
    return (len(missing) == 0, missing)


def get_supabase() -> Client | None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        return None
    return create_client(url, key)


def fetch_user_by_login_id(sb: Client, login_id: str) -> dict[str, Any] | None:
    res = (
        sb.table("user")
        .select("id,login_id,password_hash")
        .eq("login_id", login_id.strip())
        .limit(1)
        .execute()
    )
    rows = res.data or []
    return rows[0] if rows else None


def insert_user_row(sb: Client, login_id: str, password_hash: str) -> str:
    new_id = str(uuid.uuid4())
    sb.table("user").insert(
        {"id": new_id, "login_id": login_id.strip(), "password_hash": password_hash}
    ).execute()
    return new_id


def list_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    res = (
        sb.table("chat_sessions")
        .select("id,title,updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def insert_session(sb: Client, session_id: str, title: str, user_id: str) -> None:
    sb.table("chat_sessions").insert(
        {"id": session_id, "title": title, "user_id": user_id}
    ).execute()


def update_session_title(sb: Client, session_id: str, title: str, user_id: str) -> None:
    sb.table("chat_sessions").update({"title": title}).eq("id", session_id).eq(
        "user_id", user_id
    ).execute()


def touch_session(sb: Client, session_id: str, user_id: str) -> None:
    sb.table("chat_sessions").update(
        {"updated_at": datetime.now(timezone.utc).isoformat()}
    ).eq("id", session_id).eq("user_id", user_id).execute()


def delete_messages(sb: Client, session_id: str, user_id: str) -> None:
    sb.table("chat_messages").delete().eq("session_id", session_id).eq(
        "user_id", user_id
    ).execute()


def save_chat_messages(
    sb: Client, session_id: str, user_id: str, messages: list[dict[str, str]]
) -> None:
    delete_messages(sb, session_id, user_id)
    rows = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "msg_index": i,
            "role": m["role"],
            "content": m["content"],
        }
        for i, m in enumerate(messages)
    ]
    for start in range(0, len(rows), 50):
        batch = rows[start : start + 50]
        if batch:
            sb.table("chat_messages").insert(batch).execute()


def load_chat_messages(sb: Client, session_id: str, user_id: str) -> list[dict[str, str]]:
    res = (
        sb.table("chat_messages")
        .select("role,content,msg_index")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("msg_index")
        .execute()
    )
    rows = res.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def delete_session_cascade(sb: Client, session_id: str, user_id: str) -> None:
    sb.table("chat_sessions").delete().eq("id", session_id).eq("user_id", user_id).execute()


def list_vector_filenames(sb: Client, session_id: str, user_id: str) -> list[str]:
    res = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    names: set[str] = set()
    for row in res.data or []:
        fn = row.get("file_name")
        if fn:
            names.add(str(fn))
    return sorted(names)


def embed_and_upsert_pdfs(
    sb: Client,
    session_id: str,
    user_id: str,
    uploaded_files: list[Any],
    api_key: str,
) -> list[str]:
    all_docs: list[Document] = []
    file_names: list[str] = []
    for uf in uploaded_files:
        fname = uf.name
        file_names.append(fname)
        suffix = Path(fname).suffix.lower() or ".pdf"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            for doc in loader.load():
                doc.metadata = doc.metadata or {}
                doc.metadata["file_name"] = fname
                all_docs.append(doc)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not all_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(all_docs)

    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        dimensions=EMBED_DIM,
        api_key=api_key,
    )
    texts = [d.page_content for d in splits]
    metas = [d.metadata.get("file_name") or "unknown.pdf" for d in splits]

    rows: list[dict[str, Any]] = []
    for i in range(0, len(texts), VECTOR_BATCH):
        batch_t = texts[i : i + VECTOR_BATCH]
        batch_fn = metas[i : i + VECTOR_BATCH]
        vecs = embeddings.embed_documents(batch_t)
        for t, fn, vec in zip(batch_t, batch_fn, vecs):
            rows.append(
                {
                    "session_id": session_id,
                    "user_id": user_id,
                    "content": t,
                    "embedding": vec,
                    "file_name": fn,
                    "metadata": {},
                }
            )

    for start in range(0, len(rows), 20):
        batch = rows[start : start + 20]
        if batch:
            sb.table("vector_documents").insert(batch).execute()

    return sorted(set(file_names))


def retrieve_context_rpc(
    sb: Client,
    session_id: str,
    user_id: str,
    question: str,
    api_key: str,
) -> str:
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        dimensions=EMBED_DIM,
        api_key=api_key,
    )
    qvec = embeddings.embed_query(question)
    try:
        res = sb.rpc(
            "match_vector_documents_user",
            {
                "query_embedding": qvec,
                "match_count": 10,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC match_vector_documents_user 실패, 폴백 검색: %s", exc)
        return _retrieve_context_fallback(sb, session_id, user_id, question, api_key)

    parts: list[str] = []
    for row in res.data or []:
        c = row.get("content") or ""
        if c:
            parts.append(c)
    return "\n\n".join(parts)


def _retrieve_context_fallback(
    sb: Client,
    session_id: str,
    user_id: str,
    question: str,
    api_key: str,
) -> str:
    res = (
        sb.table("vector_documents")
        .select("content,embedding")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .limit(200)
        .execute()
    )
    rows = res.data or []
    if not rows:
        return ""

    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        dimensions=EMBED_DIM,
        api_key=api_key,
    )
    qvec = embeddings.embed_query(question)

    def cos_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    scored: list[tuple[float, str]] = []
    for row in rows:
        emb = row.get("embedding")
        if isinstance(emb, str):
            continue
        if not isinstance(emb, list):
            continue
        if len(emb) != len(qvec):
            continue
        content = row.get("content") or ""
        scored.append((cos_sim(qvec, emb), content))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join(c for _, c in scored[:10])


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def generate_session_title_llm(api_key: str, user_q: str, answer: str) -> str:
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.3, api_key=api_key)
    prompt = (
        "다음 첫 질문과 첫 답변을 바탕으로, 이 대화방의 짧은 제목을 한국어로 한 줄만 작성하세요. "
        "30자 이내, 따옴표나 부가 설명 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{user_q[:2000]}\n\n[답변]\n{answer[:4000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
        title = remove_separators(str(raw)).strip().splitlines()[0][:120]
        return title or "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("제목 생성 실패: %s", exc)
        return "새 세션"


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("후속 질문 생성 실패: %s", exc)
        return ""
    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def duplicate_session_snapshot(
    sb: Client,
    source_session_id: str,
    user_id: str,
    api_key: str,
) -> str | None:
    msgs = load_chat_messages(sb, source_session_id, user_id)
    if not msgs:
        st.warning("복사할 대화가 없습니다.")
        return None

    first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    first_asst = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
    title = (
        generate_session_title_llm(api_key, first_user, first_asst)
        if first_user and first_asst
        else "저장된 세션"
    )

    new_id = str(uuid.uuid4())
    insert_session(sb, new_id, title, user_id)
    save_chat_messages(sb, new_id, user_id, msgs)

    vres = (
        sb.table("vector_documents")
        .select("content,embedding,file_name,metadata")
        .eq("session_id", source_session_id)
        .eq("user_id", user_id)
        .execute()
    )
    vrows = vres.data or []
    insert_batch: list[dict[str, Any]] = []
    for row in vrows:
        emb = row.get("embedding")
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except json.JSONDecodeError:
                continue
        if not isinstance(emb, list):
            continue
        insert_batch.append(
            {
                "session_id": new_id,
                "user_id": user_id,
                "content": row.get("content") or "",
                "embedding": emb,
                "file_name": row.get("file_name") or "unknown.pdf",
                "metadata": row.get("metadata") or {},
            }
        )
    for start in range(0, len(insert_batch), 20):
        chunk = insert_batch[start : start + 20]
        if chunk:
            sb.table("vector_documents").insert(chunk).execute()

    touch_session(sb, new_id, user_id)
    return new_id


def autosave_session(
    sb: Client,
    session_id: str,
    user_id: str,
    messages: list[dict[str, str]],
    api_key: str,
) -> None:
    save_chat_messages(sb, session_id, user_id, messages)
    touch_session(sb, session_id, user_id)

    users = [m for m in messages if m["role"] == "user"]
    assts = [m for m in messages if m["role"] == "assistant"]
    if len(users) >= 1 and len(assts) >= 1:
        t = generate_session_title_llm(api_key, users[0]["content"], assts[0]["content"])
        update_session_title(sb, session_id, t, user_id)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "mu_chat_history": [],
        "mu_conversation_memory": [],
        "mu_current_session_id": None,
        "mu_processed_names": [],
        "mu_boot_complete": False,
        "mu_show_vectordb": False,
        "mu_pending_select_session": None,
        "mu_user_id": None,
        "mu_login_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _logout() -> None:
    st.session_state.mu_user_id = None
    st.session_state.mu_login_id = None
    st.session_state.mu_chat_history = []
    st.session_state.mu_conversation_memory = []
    st.session_state.mu_current_session_id = None
    st.session_state.mu_processed_names = []
    st.session_state.mu_boot_complete = False
    st.session_state.pop("multiusers_session_select", None)


def _render_auth_sidebar(sb: Client | None, ok: bool, missing: list[str]) -> None:
    st.subheader("로그인 / 회원가입")
    if not ok:
        st.warning(
            "다음 값을 Streamlit secrets 또는 `AI-Education/.env`에 설정해 주세요: "
            + ", ".join(missing)
        )
    elif sb is None:
        st.warning("Supabase 클라이언트를 만들 수 없습니다.")
        return

    tab_login, tab_reg = st.tabs(["로그인", "회원가입"])
    with tab_login:
        lid = st.text_input("로그인 ID", key="mu_login_id_input")
        pw = st.text_input("비밀번호", type="password", key="mu_login_pw_input")
        if st.button("로그인", key="mu_btn_login"):
            if not lid.strip() or not pw:
                st.warning("로그인 ID와 비밀번호를 입력하세요.")
            else:
                row = fetch_user_by_login_id(sb, lid)
                if not row or not verify_password(pw, row.get("password_hash") or ""):
                    st.error("로그인 정보가 올바르지 않습니다.")
                else:
                    st.session_state.mu_user_id = str(row["id"])
                    st.session_state.mu_login_id = str(row["login_id"])
                    st.session_state.mu_boot_complete = False
                    st.success("로그인되었습니다.")
                    st.rerun()
    with tab_reg:
        rid = st.text_input("새 로그인 ID", key="mu_reg_id_input")
        rp1 = st.text_input("비밀번호", type="password", key="mu_reg_pw1")
        rp2 = st.text_input("비밀번호 확인", type="password", key="mu_reg_pw2")
        if st.button("회원가입", key="mu_btn_register"):
            if not rid.strip():
                st.warning("로그인 ID를 입력하세요.")
            elif len(rid.strip()) < 2:
                st.warning("로그인 ID는 2자 이상으로 해 주세요.")
            elif not rp1:
                st.warning("비밀번호를 입력하세요.")
            elif rp1 != rp2:
                st.warning("비밀번호가 일치하지 않습니다.")
            else:
                if fetch_user_by_login_id(sb, rid):
                    st.error("이미 사용 중인 로그인 ID입니다.")
                else:
                    try:
                        ph = hash_password(rp1)
                        uid = insert_user_row(sb, rid, ph)
                        st.session_state.mu_user_id = uid
                        st.session_state.mu_login_id = rid.strip()
                        st.session_state.mu_boot_complete = False
                        st.success("가입이 완료되었습니다. 자동으로 로그인됩니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("회원가입 실패: %s", exc)
                        st.error(f"회원가입 처리 중 오류: {exc}")


def main() -> None:
    st.set_page_config(
        page_title=CHATBOT_DISPLAY_NAME,
        page_icon="📚",
        layout="wide",
    )
    apply_config_from_env_and_secrets()
    _init_state()

    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<h1 style="text-align:center; font-size:4rem !important; margin:0;">
  <span style="color:#1f77b4 !important;">재정경제부</span>
  <span style="color:#ffd700 !important;">RAG 챗봇</span>
</h1>
<p style="text-align:center; color:#666; margin-top:0.5rem;">{CHATBOT_DISPLAY_NAME}</p>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()

    ok, missing = env_status()
    sb = get_supabase() if ok else None
    user_id: str | None = st.session_state.mu_user_id

    with st.sidebar:
        if user_id:
            st.markdown(f"**로그인:** `{st.session_state.mu_login_id or ''}`")
            if st.button("로그아웃", key="mu_logout"):
                _logout()
                st.rerun()
            st.divider()

    if not user_id:
        with st.sidebar:
            _render_auth_sidebar(sb, ok, missing)
        st.info("사이드바에서 로그인하거나 회원가입한 뒤 이용할 수 있습니다.")
        return

    if not st.session_state.mu_boot_complete:
        if sb is not None:
            try:
                sess = list_sessions(sb, user_id)
                if not sess:
                    nid = str(uuid.uuid4())
                    insert_session(sb, nid, "새 세션", user_id)
                    st.session_state.mu_current_session_id = nid
                    sess = list_sessions(sb, user_id)
                if st.session_state.mu_current_session_id is None and sess:
                    st.session_state.mu_current_session_id = str(sess[0]["id"])
                sid = st.session_state.mu_current_session_id
                if sid and not st.session_state.mu_chat_history:
                    st.session_state.mu_chat_history = load_chat_messages(sb, sid, user_id)
                    st.session_state.mu_conversation_memory = list(
                        st.session_state.mu_chat_history
                    )
                    st.session_state.mu_processed_names = list_vector_filenames(
                        sb, sid, user_id
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("초기 부트 실패: %s", exc)
                st.error(
                    f"초기화 중 오류가 발생했습니다. `multiusers_schema.sql` 적용 여부와 "
                    f"`user_id` 컬럼을 확인하세요.\n\n`{exc}`"
                )
        st.session_state.mu_boot_complete = True

    with st.sidebar:
        if not ok:
            st.warning(
                "다음 환경 변수를 Streamlit secrets 또는 `AI-Education/.env`에 설정해 주세요: "
                + ", ".join(missing)
            )
        elif sb is None:
            st.warning("Supabase 클라이언트를 만들 수 없습니다.")

        sessions: list[dict[str, Any]] = []
        if sb is not None:
            try:
                sessions = list_sessions(sb, user_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("세션 목록 로드 실패: %s", exc)
                st.error(f"세션 목록을 불러오지 못했습니다: {exc}")

        session_ids = [str(s["id"]) for s in sessions]
        titles = {str(s["id"]): str(s.get("title") or "제목 없음") for s in sessions}

        def _label(sid: str) -> str:
            t = titles.get(sid, sid)
            return t if len(t) <= 60 else t[:57] + "..."

        if st.session_state.mu_current_session_id is None and session_ids:
            st.session_state.mu_current_session_id = session_ids[0]

        if st.session_state.mu_pending_select_session:
            st.session_state.mu_current_session_id = st.session_state.mu_pending_select_session
            st.session_state.mu_pending_select_session = None
            st.session_state.pop("multiusers_session_select", None)
            st.rerun()
        if sb is not None and session_ids:
            default_idx = 0
            if (
                st.session_state.mu_current_session_id
                and st.session_state.mu_current_session_id in session_ids
            ):
                default_idx = session_ids.index(st.session_state.mu_current_session_id)

            picked = st.selectbox(
                "세션 선택 (선택 시 자동 로드)",
                session_ids,
                index=default_idx,
                format_func=_label,
                key="multiusers_session_select",
            )
            if picked != st.session_state.mu_current_session_id:
                st.session_state.mu_current_session_id = picked
                try:
                    st.session_state.mu_chat_history = load_chat_messages(sb, picked, user_id)
                    st.session_state.mu_conversation_memory = list(
                        st.session_state.mu_chat_history
                    )
                    st.session_state.mu_processed_names = list_vector_filenames(
                        sb, picked, user_id
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("세션 자동 로드 실패: %s", exc)
                    st.error(f"세션을 불러오지 못했습니다: {exc}")
                st.rerun()

        b1, b2 = st.columns(2)
        with b1:
            if st.button("세션저장", key="mu_save") and sb is not None:
                sid = st.session_state.mu_current_session_id
                if not sid:
                    st.warning("저장할 세션이 없습니다.")
                elif not st.session_state.mu_chat_history:
                    st.warning("저장할 대화가 없습니다.")
                else:
                    try:
                        key = os.getenv("OPENAI_API_KEY", "").strip()
                        if not key:
                            st.warning("OPENAI_API_KEY가 필요합니다.")
                        else:
                            nid = duplicate_session_snapshot(sb, sid, user_id, key)
                            if nid:
                                st.success("새 세션으로 저장되었습니다.")
                                st.session_state.pop("multiusers_session_select", None)
                                st.session_state.mu_pending_select_session = nid
                                st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("세션 저장 실패: %s", exc)
                        st.error(str(exc))
        with b2:
            if st.button("세션로드", key="mu_load") and sb is not None:
                sid = st.session_state.get("multiusers_session_select")
                if not sid:
                    st.warning("먼저 세션을 선택하세요.")
                else:
                    try:
                        st.session_state.mu_chat_history = load_chat_messages(sb, sid, user_id)
                        st.session_state.mu_conversation_memory = list(
                            st.session_state.mu_chat_history
                        )
                        st.session_state.mu_current_session_id = sid
                        st.session_state.mu_processed_names = list_vector_filenames(
                            sb, sid, user_id
                        )
                        st.success("세션을 불러왔습니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

        b3, b4 = st.columns(2)
        with b3:
            if st.button("세션삭제", key="mu_del") and sb is not None:
                sid = st.session_state.get("multiusers_session_select")
                if not sid:
                    st.warning("삭제할 세션을 선택하세요.")
                else:
                    try:
                        delete_session_cascade(sb, sid, user_id)
                        st.session_state.pop("multiusers_session_select", None)
                        remaining = list_sessions(sb, user_id)
                        if not remaining:
                            nid = str(uuid.uuid4())
                            insert_session(sb, nid, "새 세션", user_id)
                            st.session_state.mu_current_session_id = nid
                            st.session_state.mu_chat_history = []
                            st.session_state.mu_conversation_memory = []
                            st.session_state.mu_processed_names = []
                        else:
                            nid2 = str(remaining[0]["id"])
                            st.session_state.mu_current_session_id = nid2
                            st.session_state.mu_chat_history = load_chat_messages(
                                sb, nid2, user_id
                            )
                            st.session_state.mu_conversation_memory = list(
                                st.session_state.mu_chat_history
                            )
                            st.session_state.mu_processed_names = list_vector_filenames(
                                sb, nid2, user_id
                            )
                        st.success("세션이 삭제되었습니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))
        with b4:
            if st.button("화면초기화", key="mu_reset") and sb is not None:
                new_id = str(uuid.uuid4())
                try:
                    insert_session(sb, new_id, "새 세션", user_id)
                    st.session_state.mu_chat_history = []
                    st.session_state.mu_conversation_memory = []
                    st.session_state.mu_processed_names = []
                    st.session_state.mu_current_session_id = new_id
                    st.session_state.mu_pending_select_session = new_id
                    st.session_state.pop("multiusers_session_select", None)
                    st.success("새 세션으로 화면을 초기화했습니다.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        if st.button("vectordb", key="mu_vdb_toggle"):
            st.session_state.mu_show_vectordb = not st.session_state.mu_show_vectordb

        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
            key="mu_pdf_upload",
        )
        if st.button("파일 처리하기", key="mu_pdf_btn"):
            if not sb:
                st.warning("Supabase 연결이 필요합니다.")
            elif not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            elif not st.session_state.mu_current_session_id:
                st.warning("세션을 먼저 선택하거나 화면초기화로 세션을 만드세요.")
            else:
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
                if not api_key:
                    st.warning("OPENAI_API_KEY가 필요합니다.")
                else:
                    try:
                        names = embed_and_upsert_pdfs(
                            sb,
                            st.session_state.mu_current_session_id,
                            user_id,
                            list(uploads),
                            api_key,
                        )
                        st.session_state.mu_processed_names = names
                        autosave_session(
                            sb,
                            st.session_state.mu_current_session_id,
                            user_id,
                            st.session_state.mu_chat_history,
                            api_key,
                        )
                        st.success("PDF가 벡터 DB에 반영되었습니다.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("PDF 처리 실패: %s", exc)
                        st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.mu_processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.mu_processed_names:
                st.text(f"- {name}")

        mem_count = len(st.session_state.mu_conversation_memory)
        settings_text = (
            f"LLM: {CHAT_MODEL}\n"
            f"임베딩: {EMBED_MODEL} ({EMBED_DIM}차원)\n"
            f"사용자 ID: {user_id}\n"
            f"현재 세션 ID: {st.session_state.mu_current_session_id or '(없음)'}\n"
            f"처리된 PDF(이름 기준): {len(st.session_state.mu_processed_names)}\n"
            f"대화 메시지 수: {mem_count}"
        )
        st.text(settings_text)

    if (
        st.session_state.mu_show_vectordb
        and sb is not None
        and st.session_state.mu_current_session_id
    ):
        with st.expander("현재 세션 vectordb 파일 목록", expanded=True):
            try:
                files = list_vector_filenames(
                    sb, st.session_state.mu_current_session_id, user_id
                )
                if files:
                    for f in files:
                        st.text(f"- {f}")
                else:
                    st.info("저장된 벡터 문서가 없습니다.")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    for msg in st.session_state.mu_chat_history:
        role = msg["role"]
        content = remove_separators(msg["content"])
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    if not ok or sb is None:
        st.error("환경 설정을 완료한 뒤 다시 시도해 주세요.")
        return

    if not st.session_state.mu_current_session_id:
        st.error("활성 세션이 없습니다. 사이드바에서 세션을 선택하거나 화면초기화를 눌러 주세요.")
        return

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        st.error("OPENAI_API_KEY가 필요합니다.")
        return

    st.session_state.mu_chat_history.append({"role": "user", "content": user_input})
    st.session_state.mu_conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.mu_conversation_memory) > 50:
        st.session_state.mu_conversation_memory = st.session_state.mu_conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        llm = ChatOpenAI(
            model=CHAT_MODEL,
            temperature=0.7,
            api_key=api_key,
        )
        try:
            mem_txt = _format_memory_block(st.session_state.mu_conversation_memory[:-1])
            context = retrieve_context_rpc(
                sb,
                st.session_state.mu_current_session_id,
                user_id,
                user_input,
                api_key,
            )
            sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서가 비어 있으면 일반 지식으로 답하되 한계를 밝히세요.
[대화 맥락]
{mem_txt or "(없음)"}

[참고 문서]
{context or "(없음)"}
"""
            messages = [SystemMessage(content=sys), HumanMessage(content=user_input)]
            acc = ""
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", "") or ""
                if piece:
                    acc += piece
                    placeholder.markdown(remove_separators(acc) + "▌")
            full_answer = remove_separators(acc)
            placeholder.markdown(full_answer)

            follow = _generate_followup_section(llm, user_input, full_answer)
            if follow:
                full_answer += follow
                placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = remove_separators(
                f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            )
            placeholder.markdown(full_answer)

        st.session_state.mu_chat_history.append(
            {"role": "assistant", "content": full_answer}
        )
        st.session_state.mu_conversation_memory.append(
            {"role": "assistant", "content": full_answer}
        )
        if len(st.session_state.mu_conversation_memory) > 50:
            st.session_state.mu_conversation_memory = st.session_state.mu_conversation_memory[
                -50:
            ]

        try:
            autosave_session(
                sb,
                st.session_state.mu_current_session_id,
                user_id,
                st.session_state.mu_chat_history,
                api_key,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("자동 저장 실패: %s", exc)


if __name__ == "__main__":
    main()
