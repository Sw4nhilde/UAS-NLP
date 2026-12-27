"""TokoCare Customer Support Chat — Minimal ChatGPT-inspired Streamlit UI.

Designed according to antislop-design principles:
- Domain hue: #0F766E deep teal (5.5:1 contrast with white text)
- Surfaces: #FFFFFF canvas, #F8FAFC sidebar, #F1F5F9 user bubble, #E2E8F0 border
- Typography: Cabinet Grotesk (display) + Inter (body 400/500/600)
- Zero emoji icons (uses native Material icon set consistently)
- End-user UI only: New Conversation, History, FAQ, and Chat
"""

from __future__ import annotations

import html
import os
import uuid
from datetime import datetime
from typing import Any

import streamlit as st

from agent import (
    BaseLLMBackend,
    LocalQwenBackend,
    RemoteOpenAICompatBackend,
    TokoCareAgent,
)
from config import DEFAULT_MODEL_ID, FAQ_ITEMS, STARTER_PROMPTS
from tools import clone_default_database

st.set_page_config(
    page_title="TokoCare — Layanan Pelanggan",
    page_icon=":material/support_agent:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design tokens & ChatGPT-inspired calm layout CSS
# Palette: deep teal #0F766E [domain table: default/care], neutrals #FFFFFF/#F8FAFC/#F1F5F9/#E2E8F0/#0F172A/#475569
# Type: Cabinet Grotesk (display) + Inter (body, weights 400/500/600)
st.markdown(
    """
    <link rel="preconnect" href="https://api.fontshare.com">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://api.fontshare.com/v2/css?f[]=cabinet-grotesk@500,600,700&display=swap" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">

    <style>
      :root {
        --tc-brand: #0F766E;
        --tc-brand-hover: #115E59;
        --tc-brand-soft: #F0FDFA;
        --tc-bg: #FFFFFF;
        --tc-sidebar: #F8FAFC;
        --tc-surface-muted: #F1F5F9;
        --tc-border: #E2E8F0;
        --tc-text: #0F172A;
        --tc-muted: #475569;
        --tc-font-display: 'Cabinet Grotesk', 'Bricolage Grotesque', system-ui, sans-serif;
        --tc-font-body: 'Inter', system-ui, -apple-system, sans-serif;
      }

      html, body, [class*="css"], .stApp {
        font-family: var(--tc-font-body);
        color: var(--tc-text);
        background-color: var(--tc-bg);
      }

      /* Hide default Streamlit chrome that distracts end users */
      #MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stStatusWidget"] {
        visibility: hidden;
      }
      header[data-testid="stHeader"] {
        background-color: var(--tc-bg);
        border-bottom: 1px solid transparent;
      }

      /* Sidebar styling: solid surface, calm border, no glass */
      section[data-testid="stSidebar"] {
        background-color: var(--tc-sidebar);
        border-right: 1px solid var(--tc-border);
      }
      section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
      }

      /* Wordmark */
      .tc-brand {
        font-family: var(--tc-font-display);
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--tc-text);
        margin: 0 0 1rem 0.25rem;
        line-height: 1.2;
      }
      .tc-brand-dot {
        color: var(--tc-brand);
      }

      /* Sidebar section headings */
      .tc-side-label {
        font-family: var(--tc-font-body);
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--tc-muted);
        margin: 1.15rem 0 0.4rem 0.25rem;
      }
      .tc-empty-history {
        font-size: 0.84rem;
        color: var(--tc-muted);
        margin: 0.25rem 0 0.5rem 0.25rem;
        line-height: 1.45;
      }

      /* Sidebar buttons: crisp left-aligned nav rows */
      section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        text-align: left;
        border-radius: 8px;
        font-size: 0.875rem;
        font-weight: 500;
        padding: 0.45rem 0.65rem;
        border: 1px solid transparent;
        background-color: transparent;
        color: var(--tc-text);
        box-shadow: none;
        transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
      }
      section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: var(--tc-surface-muted);
        border-color: var(--tc-border);
        color: var(--tc-text);
      }
      section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: var(--tc-brand);
        color: #FFFFFF;
        border-color: var(--tc-brand);
      }
      section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background-color: var(--tc-brand-hover);
        border-color: var(--tc-brand-hover);
        color: #FFFFFF;
      }
      section[data-testid="stSidebar"] .stButton > button[kind="secondary"].active-thread,
      section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] .tc-active-marker + div button {
        background-color: var(--tc-brand-soft);
        border-color: #99F6E4;
        color: var(--tc-text);
        font-weight: 600;
      }

      /* Sidebar FAQ accordions */
      section[data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid var(--tc-border);
        border-radius: 8px;
        background-color: var(--tc-bg);
        margin-bottom: 0.4rem;
      }
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
        font-size: 0.83rem;
        font-weight: 500;
        color: var(--tc-text);
        padding: 0.45rem 0.6rem;
      }
      section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] p {
        font-size: 0.81rem;
        line-height: 1.5;
        color: var(--tc-muted);
      }

      /* Centered ChatGPT-like main column */
      .main .block-container,
      section[data-testid="stMain"] .block-container {
        max-width: 780px;
        padding-top: 2.25rem;
        padding-bottom: 6rem;
        margin: 0 auto;
      }

      /* Empty state greeting */
      .tc-hero {
        text-align: center;
        margin: 3.5rem auto 2rem auto;
        max-width: 600px;
      }
      .tc-hero h1 {
        font-family: var(--tc-font-display);
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: var(--tc-text);
        margin: 0 0 0.55rem 0;
        line-height: 1.2;
      }
      .tc-hero p {
        font-family: var(--tc-font-body);
        font-size: 0.98rem;
        font-weight: 400;
        color: var(--tc-muted);
        margin: 0;
        line-height: 1.55;
      }

      /* Starter prompt cards on main canvas */
      section[data-testid="stMain"] .stButton > button {
        border-radius: 12px;
        border: 1px solid var(--tc-border);
        background-color: var(--tc-bg);
        color: var(--tc-text);
        text-align: left;
        justify-content: flex-start;
        padding: 0.85rem 1rem;
        min-height: 3.5rem;
        font-size: 0.9rem;
        font-weight: 500;
        line-height: 1.4;
        box-shadow: none;
        transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
      }
      section[data-testid="stMain"] .stButton > button:hover {
        background-color: var(--tc-sidebar);
        border-color: #94A3B8;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
      }

      /* Chat message rhythm */
      [data-testid="stChatMessage"] {
        background-color: transparent;
        padding: 0.75rem 0;
        gap: 0.85rem;
      }
      [data-testid="stChatMessage"] p,
      [data-testid="stChatMessage"] li {
        font-size: 0.95rem;
        line-height: 1.65;
        color: var(--tc-text);
      }
      /* Subtle user bubble matching ChatGPT calm contrast */
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        background-color: var(--tc-surface-muted);
        border: 1px solid var(--tc-border);
        border-radius: 12px;
        padding: 0.7rem 1rem;
        max-width: 82%;
        flex: 0 1 auto;
      }
      [data-testid="stChatMessageAvatarAssistant"] {
        background-color: var(--tc-brand);
        color: #FFFFFF;
        border-radius: 9999px;
      }
      [data-testid="stChatMessageAvatarUser"] {
        background-color: #E2E8F0;
        color: var(--tc-text);
        border-radius: 9999px;
      }

      /* Semantic confirmation strip when a ticket or refund is issued */
      .tc-ticket-strip {
        margin-top: 0.65rem;
        padding: 0.55rem 0.85rem;
        border-left: 3px solid var(--tc-brand);
        background-color: var(--tc-brand-soft);
        border-radius: 6px;
        font-size: 0.85rem;
        color: var(--tc-text);
        line-height: 1.45;
      }
      .tc-ticket-strip strong {
        font-weight: 600;
        color: var(--tc-brand-hover);
      }

      /* Bottom composer styling */
      [data-testid="stBottom"] {
        background-color: var(--tc-bg);
      }
      [data-testid="stBottom"] > div {
        max-width: 780px;
        margin: 0 auto;
        padding-bottom: 0.6rem;
      }
      [data-testid="stChatInput"] {
        border: 1px solid var(--tc-border);
        border-radius: 12px;
        background-color: var(--tc-bg);
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        transition: border-color 150ms ease, box-shadow 150ms ease;
      }
      [data-testid="stChatInput"]:focus-within {
        border-color: var(--tc-brand);
        box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14);
      }
      [data-testid="stChatInput"] textarea {
        font-family: var(--tc-font-body);
        font-size: 0.95rem;
        color: var(--tc-text);
      }
      [data-testid="stChatInputSubmitButton"] {
        background-color: var(--tc-brand);
        color: #FFFFFF;
        border-radius: 8px;
        transition: background-color 150ms ease;
      }
      [data-testid="stChatInputSubmitButton"]:hover {
        background-color: var(--tc-brand-hover);
      }

      /* Accessible focus ring for all controls */
      button:focus-visible,
      textarea:focus-visible,
      input:focus-visible,
      summary:focus-visible {
        outline: 2px solid var(--tc-brand);
        outline-offset: 2px;
      }

      .tc-footer-note {
        text-align: center;
        font-size: 0.76rem;
        color: var(--tc-muted);
        margin-top: 0.35rem;
      }

      /* Motion gate: MO10 P0 */
      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
          transition-duration: 0.01ms !important;
          animation-duration: 0.01ms !important;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, os.getenv(key, default)))
    except Exception:
        return os.getenv(key, default)


@st.cache_resource(show_spinner=False)
def _load_local_backend(model_id: str) -> LocalQwenBackend:
    return LocalQwenBackend(model_id=model_id, prefer_gpu=True)


def _get_backend() -> BaseLLMBackend:
    """Automatically pick Remote API if configured in secrets/env, else local Qwen2.5."""
    api_key = _get_secret("API_KEY", "").strip()
    if api_key:
        return RemoteOpenAICompatBackend(
            api_key=api_key,
            base_url=_get_secret("API_BASE_URL", "https://router.huggingface.co/v1"),
            model_id=_get_secret("API_MODEL_ID", DEFAULT_MODEL_ID),
        )
    return _load_local_backend(_get_secret("MODEL_ID", DEFAULT_MODEL_ID))


def _new_conversation() -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:10],
        "title": "Percakapan baru",
        "created_at": datetime.now().strftime("%H:%M"),
        "messages": [],
    }


def _init_state() -> None:
    if "conversations" not in st.session_state:
        first = _new_conversation()
        st.session_state.conversations = [first]
        st.session_state.active_conv_id = first["id"]
    if "database" not in st.session_state:
        st.session_state.database = clone_default_database()
    if "refund_store" not in st.session_state:
        st.session_state.refund_store = {}
    if "ticket_store" not in st.session_state:
        st.session_state.ticket_store = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _get_active_conversation() -> dict[str, Any]:
    for conv in st.session_state.conversations:
        if conv["id"] == st.session_state.active_conv_id:
            return conv
    first = _new_conversation()
    st.session_state.conversations.insert(0, first)
    st.session_state.active_conv_id = first["id"]
    return first


def _start_new_conversation() -> None:
    current = _get_active_conversation()
    # Reuse the current conversation if it's still empty
    if not current["messages"]:
        return
    fresh = _new_conversation()
    st.session_state.conversations.insert(0, fresh)
    st.session_state.active_conv_id = fresh["id"]


def _short_title(text: str, limit: int = 34) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _extract_ticket_badge(result) -> dict[str, str] | None:
    if result.followup_tool_result and result.followup_tool_result.get("refund_id"):
        return {
            "label": "Refund disetujui",
            "id": str(result.followup_tool_result["refund_id"]),
            "sla": str(result.followup_tool_result.get("estimasi_dana", "1x24 jam")),
        }
    tr = result.tool_result or {}
    if tr.get("ticket_id"):
        kind = str(tr.get("jenis_tiket", "TIKET"))
        label_map = {
            "RETUR_REFUND": "Tiket retur dibuat",
            "VERIFIKASI_PEMBAYARAN": "Tiket verifikasi pembayaran dibuat",
            "ESKALASI_MANUSIA": "Tiket eskalasi dibuat",
        }
        return {
            "label": label_map.get(kind, "Tiket layanan dibuat"),
            "id": str(tr["ticket_id"]),
            "sla": str(tr.get("sla", "")),
        }
    return None


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="tc-brand">TokoCare<span class="tc-brand-dot">.</span></div>',
            unsafe_allow_html=True,
        )

        if st.button(
            "Percakapan baru",
            key="btn_new_conv",
            icon=":material/edit_square:",
            type="primary",
            width="stretch",
        ):
            _start_new_conversation()
            st.rerun()

        # History section
        st.markdown('<div class="tc-side-label">Riwayat</div>', unsafe_allow_html=True)
        saved_convs = [c for c in st.session_state.conversations if c["messages"]]
        if not saved_convs:
            st.markdown(
                '<div class="tc-empty-history">Belum ada riwayat percakapan.</div>',
                unsafe_allow_html=True,
            )
        else:
            for conv in saved_convs:
                is_active = conv["id"] == st.session_state.active_conv_id
                prefix = "Sedang dibuka · " if is_active else ""
                if is_active:
                    st.markdown('<span class="tc-active-marker"></span>', unsafe_allow_html=True)
                if st.button(
                    conv["title"],
                    key=f"hist_{conv['id']}",
                    icon=":material/chat_bubble_outline:",
                    help=f"{prefix}Dimulai pukul {conv['created_at']}",
                    width="stretch",
                ):
                    st.session_state.active_conv_id = conv["id"]
                    st.rerun()

        # FAQ section
        st.markdown('<div class="tc-side-label">FAQ</div>', unsafe_allow_html=True)
        for idx, item in enumerate(FAQ_ITEMS):
            with st.expander(item["q"], expanded=False):
                st.write(item["a"])


def _render_empty_state() -> None:
    st.markdown(
        """
        <div class="tc-hero">
          <h1>Ada kendala dengan pesanan Anda?</h1>
          <p>Ceritakan masalah pengiriman, refund, barang rusak, pembayaran, atau akun Anda di bawah ini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="small")
    for idx, item in enumerate(STARTER_PROMPTS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(
                item["title"],
                key=f"starter_{idx}",
                icon=":material/arrow_outward:",
                width="stretch",
                help=item["prompt"],
            ):
                st.session_state.pending_prompt = item["prompt"]
                st.rerun()


def _render_messages(messages: list[dict[str, Any]]) -> None:
    for msg in messages:
        avatar = (
            ":material/support_agent:"
            if msg["role"] == "assistant"
            else ":material/person:"
        )
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            badge = msg.get("ticket_badge")
            if badge:
                label = html.escape(badge["label"])
                tid = html.escape(badge["id"])
                sla = html.escape(badge.get("sla", ""))
                sla_part = f" · Estimasi: {sla}" if sla else ""
                st.markdown(
                    f'<div class="tc-ticket-strip"><strong>{label}</strong> · '
                    f'Nomor referensi: <code>{tid}</code>{sla_part}</div>',
                    unsafe_allow_html=True,
                )


def _handle_user_message(user_prompt: str, conv: dict[str, Any]) -> None:
    was_empty = not conv["messages"]
    if was_empty:
        conv["title"] = _short_title(user_prompt)

    conv["messages"].append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar=":material/support_agent:"):
        try:
            with st.spinner("Sedang menyiapkan balasan..."):
                backend = _get_backend()
                agent = TokoCareAgent(backend)
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in conv["messages"][:-1]
                ]
                result = agent.run(
                    user_query=user_prompt,
                    history=history,
                    database=st.session_state.database,
                    refund_store=st.session_state.refund_store,
                    ticket_store=st.session_state.ticket_store,
                    synthesis_temperature=0.35,
                    max_new_tokens=420,
                )
            st.markdown(result.final_response)
            badge = _extract_ticket_badge(result)
            if badge:
                label = html.escape(badge["label"])
                tid = html.escape(badge["id"])
                sla = html.escape(badge.get("sla", ""))
                sla_part = f" · Estimasi: {sla}" if sla else ""
                st.markdown(
                    f'<div class="tc-ticket-strip"><strong>{label}</strong> · '
                    f'Nomor referensi: <code>{tid}</code>{sla_part}</div>',
                    unsafe_allow_html=True,
                )
            conv["messages"].append(
                {
                    "role": "assistant",
                    "content": result.final_response,
                    "ticket_badge": badge,
                }
            )
        except Exception:
            fallback = (
                "Maaf, layanan sedang mengalami gangguan sementara dan pesan Anda "
                "belum dapat diproses. Silakan coba kirim ulang beberapa saat lagi."
            )
            st.error(fallback)
            conv["messages"].append({"role": "assistant", "content": fallback})

    if was_empty:
        st.rerun()


def main() -> None:
    _init_state()
    _render_sidebar()

    conv = _get_active_conversation()
    if not conv["messages"]:
        _render_empty_state()
    else:
        _render_messages(conv["messages"])

    typed = st.chat_input("Tulis keluhan atau pertanyaan Anda...")
    pending = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    prompt = pending or typed

    if prompt:
        _handle_user_message(prompt, conv)

    st.markdown(
        '<div class="tc-footer-note">'
        "TokoCare Assistant · Pastikan data pribadi seperti kata sandi dan OTP tidak pernah dibagikan."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
