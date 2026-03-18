from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import requests
import streamlit as st


st.set_page_config(page_title="My AI Chat", layout="wide")

APP_DIR = Path(__file__).parent
CHATS_DIR = APP_DIR / "chats"
MEMORY_FILE = APP_DIR / "memory.json"
API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
STREAM_DELAY_SECONDS = 0.02
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def ensure_project_files() -> None:
    CHATS_DIR.mkdir(exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text("{}", encoding="utf-8")


def get_hf_token() -> Optional[str]:
    try:
        token = st.secrets.get("HF_TOKEN", "")
    except Exception:
        token = ""
    token = token.strip() if isinstance(token, str) else ""
    return token or None


def read_json_file(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json_file(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def format_timestamp(iso_value: str) -> str:
    try:
        return datetime.fromisoformat(iso_value).strftime(TIMESTAMP_FORMAT)
    except ValueError:
        return iso_value


def generate_chat_title(messages: List[Dict[str, str]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "").strip()
            if content:
                return content[:40] + ("..." if len(content) > 40 else "")
    return "New Chat"


def default_chat() -> Dict:
    now = datetime.now().isoformat()
    return {
        "id": str(uuid.uuid4()),
        "title": "New Chat",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def chat_file_path(chat_id: str) -> Path:
    return CHATS_DIR / f"{chat_id}.json"


def save_chat(chat: Dict) -> None:
    chat["title"] = generate_chat_title(chat["messages"])
    chat["updated_at"] = datetime.now().isoformat()
    write_json_file(chat_file_path(chat["id"]), chat)


def delete_chat_file(chat_id: str) -> None:
    path = chat_file_path(chat_id)
    if path.exists():
        path.unlink()


def load_all_chats() -> Dict[str, Dict]:
    chats: Dict[str, Dict] = {}
    for path in sorted(CHATS_DIR.glob("*.json")):
        chat = read_json_file(path, default=None)
        if isinstance(chat, dict) and chat.get("id"):
            chats[chat["id"]] = chat
    return chats


def load_memory() -> Dict:
    return read_json_file(MEMORY_FILE, default={})


def save_memory(memory: Dict) -> None:
    write_json_file(MEMORY_FILE, memory)


def init_session_state() -> None:
    if "initialized" in st.session_state:
        return

    chats = load_all_chats()
    if not chats:
        chat = default_chat()
        chats[chat["id"]] = chat
        save_chat(chat)

    sorted_ids = sort_chat_ids(chats)
    st.session_state.chats = chats
    st.session_state.active_chat_id = sorted_ids[0]
    st.session_state.user_memory = load_memory()
    st.session_state.part_a_test_result = None
    st.session_state.part_a_test_error = None
    st.session_state.part_a_test_ran = False
    st.session_state.initialized = True


def sort_chat_ids(chats: Dict[str, Dict]) -> List[str]:
    return sorted(
        chats.keys(),
        key=lambda chat_id: chats[chat_id].get("updated_at", ""),
        reverse=True,
    )


def build_system_prompt(memory: Dict) -> str:
    prompt = (
        "You are a helpful AI assistant in a Streamlit chat app. "
        "Answer clearly and naturally."
    )
    if memory:
        memory_blob = json.dumps(memory, ensure_ascii=False)
        prompt += (
            " Personalize your replies using these saved user details when relevant: "
            f"{memory_blob}"
        )
    return prompt


def build_messages_for_api(chat_messages: List[Dict[str, str]], memory: Dict) -> List[Dict[str, str]]:
    return [{"role": "system", "content": build_system_prompt(memory)}, *chat_messages]


def api_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def extract_error_message(response: requests.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"

    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if message:
                return message
        if isinstance(error, str):
            return error
        message = data.get("message")
        if isinstance(message, str) and message:
            return message
    return f"HTTP {response.status_code}"


def request_model_response(
    token: str,
    messages: List[Dict[str, str]],
    stream: bool = False,
) -> requests.Response:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 512,
        "stream": stream,
    }

    return requests.post(
        API_URL,
        headers=api_headers(token),
        json=payload,
        timeout=60,
        stream=stream,
    )


def stream_response_text(response: requests.Response) -> Generator[str, None, None]:
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        if not raw_line.startswith("data:"):
            continue

        data_str = raw_line[5:].strip()
        if data_str == "[DONE]":
            break

        try:
            event = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        choices = event.get("choices", [])
        if not choices:
            continue

        delta = choices[0].get("delta", {})
        content = delta.get("content")
        if content:
            yield content
            time.sleep(STREAM_DELAY_SECONDS)


def get_full_response_text(response: requests.Response) -> str:
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def extract_memory_update(token: str, user_message: str, existing_memory: Dict) -> Tuple[Dict, Optional[str]]:
    extraction_prompt = (
        "Extract personal traits, preferences, or facts from the user's message as a JSON object. "
        "Only include durable or useful details. If there is nothing worth saving, return {}. "
        "Return valid JSON only."
    )
    messages = [
        {"role": "system", "content": extraction_prompt},
        {
            "role": "user",
            "content": (
                f"Existing memory: {json.dumps(existing_memory, ensure_ascii=False)}\n"
                f"User message: {user_message}"
            ),
        },
    ]

    try:
        response = request_model_response(token, messages, stream=False)
    except requests.RequestException as exc:
        return existing_memory, f"Memory update failed: {exc}"

    if not response.ok:
        return existing_memory, f"Memory update failed: {extract_error_message(response)}"

    try:
        content = get_full_response_text(response)
        new_data = json.loads(content)
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        return existing_memory, f"Memory update failed: {exc}"

    if not isinstance(new_data, dict):
        return existing_memory, "Memory update failed: extractor did not return a JSON object."

    merged_memory = dict(existing_memory)
    for key, value in new_data.items():
        if value in ("", None, [], {}):
            continue
        merged_memory[key] = value

    return merged_memory, None


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Chats")
        if st.button("New Chat", use_container_width=True):
            chat = default_chat()
            st.session_state.chats[chat["id"]] = chat
            save_chat(chat)
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

        st.divider()
        sorted_ids = sort_chat_ids(st.session_state.chats)
        if not sorted_ids:
            st.info("No chats yet.")

        for chat_id in sorted_ids:
            chat = st.session_state.chats[chat_id]
            is_active = chat_id == st.session_state.active_chat_id
            title = chat.get("title", "Untitled Chat")
            timestamp = format_timestamp(chat.get("updated_at", chat.get("created_at", "")))
            label = f"{'[Active] ' if is_active else ''}{title}"

            row = st.columns([5, 1])
            if row[0].button(label, key=f"open_{chat_id}", use_container_width=True, type="primary" if is_active else "secondary"):
                st.session_state.active_chat_id = chat_id
                st.rerun()
            if row[1].button("✕", key=f"delete_{chat_id}", use_container_width=True):
                delete_chat_file(chat_id)
                st.session_state.chats.pop(chat_id, None)
                remaining_ids = sort_chat_ids(st.session_state.chats)
                if remaining_ids:
                    st.session_state.active_chat_id = remaining_ids[0]
                else:
                    chat = default_chat()
                    st.session_state.chats[chat["id"]] = chat
                    save_chat(chat)
                    st.session_state.active_chat_id = chat["id"]
                st.rerun()
            st.caption(timestamp)

        st.divider()
        with st.expander("User Memory", expanded=True):
            st.json(st.session_state.user_memory if st.session_state.user_memory else {})
            if st.button("Clear Memory", use_container_width=True):
                st.session_state.user_memory = {}
                save_memory({})
                st.rerun()


def render_messages(chat: Dict) -> None:
    if not chat["messages"]:
        st.info("Start a conversation to see messages here.")
        return

    for message in chat["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def append_message_to_active_chat(role: str, content: str) -> Dict:
    chat = st.session_state.chats[st.session_state.active_chat_id]
    chat["messages"].append({"role": role, "content": content})
    save_chat(chat)
    return chat


def run_part_a_test(token: Optional[str]) -> None:
    st.subheader("Part A API Connection Test")
    if not token:
        st.error("Missing Hugging Face token. Add `HF_TOKEN` to `.streamlit/secrets.toml` to continue.")
        return

    if not st.session_state.part_a_test_ran:
        try:
            response = request_model_response(
                token,
                [{"role": "user", "content": "Hello!"}],
                stream=False,
            )
        except requests.RequestException as exc:
            st.session_state.part_a_test_error = f"API request failed: {exc}"
            st.session_state.part_a_test_ran = True
        else:
            if not response.ok:
                st.session_state.part_a_test_error = f"API error: {extract_error_message(response)}"
                st.session_state.part_a_test_ran = True
            else:
                try:
                    st.session_state.part_a_test_result = get_full_response_text(response)
                    st.session_state.part_a_test_error = None
                except (KeyError, ValueError) as exc:
                    st.session_state.part_a_test_error = f"Could not parse API response: {exc}"
                st.session_state.part_a_test_ran = True

    if st.button("Run Hello Test Again", use_container_width=False):
        st.session_state.part_a_test_ran = False
        st.session_state.part_a_test_result = None
        st.session_state.part_a_test_error = None
        st.rerun()

    if st.session_state.part_a_test_error:
        st.error(st.session_state.part_a_test_error)
    elif st.session_state.part_a_test_result:
        st.success("Connection successful.")
        st.write(st.session_state.part_a_test_result)


def handle_chat_interaction(chat: Dict, token: Optional[str]) -> None:
    prompt = st.chat_input("Type your message here...")
    if not prompt:
        return

    append_message_to_active_chat("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    if not token:
        error_message = "Missing Hugging Face token. Add `HF_TOKEN` to `.streamlit/secrets.toml`."
        append_message_to_active_chat("assistant", error_message)
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    messages = build_messages_for_api(
        st.session_state.chats[st.session_state.active_chat_id]["messages"],
        st.session_state.user_memory,
    )

    with st.chat_message("assistant"):
        try:
            response = request_model_response(token, messages, stream=True)
        except requests.RequestException as exc:
            error_message = f"API request failed: {exc}"
            st.error(error_message)
            append_message_to_active_chat("assistant", error_message)
            return

        if not response.ok:
            error_message = f"API error: {extract_error_message(response)}"
            st.error(error_message)
            append_message_to_active_chat("assistant", error_message)
            return

        try:
            full_reply = st.write_stream(stream_response_text(response))
        except requests.RequestException as exc:
            error_message = f"Streaming failed: {exc}"
            st.error(error_message)
            append_message_to_active_chat("assistant", error_message)
            return

    append_message_to_active_chat("assistant", full_reply)

    updated_memory, memory_error = extract_memory_update(
        token,
        prompt,
        st.session_state.user_memory,
    )
    st.session_state.user_memory = updated_memory
    save_memory(updated_memory)
    if memory_error:
        st.warning(memory_error)


def main() -> None:
    ensure_project_files()
    init_session_state()
    token = get_hf_token()

    render_sidebar()

    active_chat = st.session_state.chats[st.session_state.active_chat_id]
    st.title("My AI Chat")
    st.caption(f"Model: {MODEL_NAME}")
    run_part_a_test(token)
    st.divider()
    render_messages(active_chat)
    handle_chat_interaction(active_chat, token)


if __name__ == "__main__":
    main()
