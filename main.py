import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from agents import Agent, FileSearchTool, RunContextWrapper, Runner, SQLiteSession, WebSearchTool
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(Path(__file__).with_name(".env"))

ENV_VECTOR_STORE_ID = os.getenv("VECTORE_STORE_ID")

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / ".life_coach_data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "life_coach_memory.db"
STATE_PATH = DATA_DIR / "coach_state.json"

STATE_DEFAULTS: dict[str, Any] = {
    "vector_store_id": None,
    "documents": [],
    "goals": [],
    "check_ins": [],
    "journal_entries": [],
}


st.set_page_config(page_title="Life Coach Agent", layout="wide")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "item"


def get_mapping_or_attr(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return dict(STATE_DEFAULTS)

    try:
        raw_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return dict(STATE_DEFAULTS)

    state = dict(STATE_DEFAULTS)
    for key, default_value in STATE_DEFAULTS.items():
        value = raw_state.get(key, default_value)
        if isinstance(default_value, list) and not isinstance(value, list):
            state[key] = []
        else:
            state[key] = value
    return state


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(
        json.dumps(state, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI()


def get_app_state() -> dict[str, Any]:
    if "app_state" not in st.session_state:
        st.session_state["app_state"] = load_state()
    return st.session_state["app_state"]


def get_agent_session() -> SQLiteSession:
    if "agent_session" not in st.session_state:
        st.session_state["agent_session"] = SQLiteSession(
            "life-coach-chat",
            str(DB_PATH),
        )
    return st.session_state["agent_session"]


async def build_ui_history(session: SQLiteSession) -> list[dict[str, Any]]:
    items = await session.get_items()
    messages: list[dict[str, Any]] = []

    for item in items:
        if item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                messages.append({"role": "user", "content": content})

        if item.get("type") == "message":
            text_parts = [
                part.get("text", "").strip()
                for part in item.get("content", [])
                if isinstance(part, dict) and part.get("text")
            ]
            if text_parts:
                messages.append({"role": "assistant", "content": "\n".join(text_parts)})

    return messages


def get_ui_messages() -> list[dict[str, Any]]:
    if "ui_messages" not in st.session_state:
        st.session_state["ui_messages"] = asyncio.run(
            build_ui_history(get_agent_session())
        )
    return st.session_state["ui_messages"]


def set_vector_store_status(status: dict[str, Any]) -> dict[str, Any]:
    st.session_state["vector_store_status"] = status
    return status


def get_vector_store_status(client: OpenAI, refresh: bool = False) -> dict[str, Any]:
    if not refresh and "vector_store_status" in st.session_state:
        return st.session_state["vector_store_status"]

    state = get_app_state()

    if ENV_VECTOR_STORE_ID:
        try:
            client.vector_stores.retrieve(ENV_VECTOR_STORE_ID)
            state["vector_store_id"] = ENV_VECTOR_STORE_ID
            save_state(state)
            return set_vector_store_status(
                {
                    "available": True,
                    "id": ENV_VECTOR_STORE_ID,
                    "source": "env",
                    "error": None,
                }
            )
        except Exception:
            return set_vector_store_status(
                {
                    "available": False,
                    "id": ENV_VECTOR_STORE_ID,
                    "source": "env",
                    "error": "The VECTORE_STORE_ID from .env could not be retrieved.",
                }
            )

    stored_id = state.get("vector_store_id")
    if stored_id:
        try:
            client.vector_stores.retrieve(stored_id)
            return set_vector_store_status(
                {
                    "available": True,
                    "id": stored_id,
                    "source": "state",
                    "error": None,
                }
            )
        except Exception:
            state["vector_store_id"] = None
            save_state(state)

    try:
        vector_store = client.vector_stores.create(
            name="Life Coach Goals and Journals",
            metadata={"app": "life-coach-agent"},
        )
        state["vector_store_id"] = vector_store.id
        save_state(state)
        return set_vector_store_status(
            {
                "available": True,
                "id": vector_store.id,
                "source": "auto_created",
                "error": None,
            }
        )
    except Exception:
        return set_vector_store_status(
            {
                "available": False,
                "id": None,
                "source": "auto_created",
                "error": "Vector store is unavailable, so file-backed coaching is disabled.",
            }
        )


def register_document(filename: str, category: str, file_id: str | None = None) -> None:
    state = get_app_state()
    state["documents"].append(
        {
            "name": filename,
            "category": category,
            "file_id": file_id,
            "added_at": utc_now(),
        }
    )
    save_state(state)


def upload_bytes_to_vector_store(
    client: OpenAI,
    filename: str,
    content: bytes,
    mime_type: str,
    category: str,
) -> tuple[bool, str]:
    status = get_vector_store_status(client)
    if not status["available"] or not status["id"]:
        return False, status["error"] or "Vector store is unavailable."

    try:
        uploaded = client.vector_stores.files.upload_and_poll(
            vector_store_id=status["id"],
            file=(filename, content, mime_type),
            attributes={
                "category": category,
                "source_name": filename[:64],
                "uploaded_at": utc_now(),
            },
        )
    except Exception as exc:
        return False, f"Failed to upload `{filename}` for file search: {exc}"

    register_document(filename, category, get_mapping_or_attr(uploaded, "id"))
    return True, f"Indexed `{filename}` for file search."


def append_goal(
    title: str,
    description: str,
    success_metric: str,
    target_date: str | None,
) -> dict[str, Any]:
    state = get_app_state()
    goal = {
        "goal_id": f"goal-{local_timestamp()}-{slugify(title)}",
        "title": title.strip(),
        "description": description.strip(),
        "success_metric": success_metric.strip(),
        "target_date": target_date or "",
        "status": "not_started",
        "created_at": utc_now(),
        "last_check_in_at": "",
    }
    state["goals"].append(goal)
    save_state(state)
    return goal


def append_journal_entry(title: str, content: str) -> dict[str, Any]:
    state = get_app_state()
    entry = {
        "entry_id": f"journal-{local_timestamp()}-{slugify(title)}",
        "title": title.strip(),
        "content": content.strip(),
        "created_at": utc_now(),
    }
    state["journal_entries"].append(entry)
    save_state(state)
    return entry


def append_check_in(
    goal_id: str,
    progress_status: str,
    summary: str,
    wins: str,
    blockers: str,
    next_step: str,
) -> dict[str, Any]:
    state = get_app_state()
    created_at = utc_now()
    check_in = {
        "check_in_id": f"checkin-{local_timestamp()}-{slugify(goal_id)}",
        "goal_id": goal_id,
        "summary": summary.strip(),
        "progress_status": progress_status,
        "wins": wins.strip(),
        "blockers": blockers.strip(),
        "next_step": next_step.strip(),
        "created_at": created_at,
    }
    state["check_ins"].append(check_in)

    for goal in state["goals"]:
        if goal["goal_id"] == goal_id:
            goal["status"] = {
                "on_track": "in_progress",
                "partially_on_track": "in_progress",
                "off_track": "blocked",
            }[progress_status]
            goal["last_check_in_at"] = created_at
            break

    save_state(state)
    return check_in


def create_text_document(title: str, category: str, content: str) -> tuple[str, bytes]:
    filename = f"{category}-{local_timestamp()}-{slugify(title)}.txt"
    body = (
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Created At: {utc_now()}\n\n"
        f"{content.strip()}\n"
    )
    return filename, body.encode("utf-8")


def get_goal_by_id(goal_id: str) -> dict[str, Any] | None:
    for goal in get_app_state()["goals"]:
        if goal["goal_id"] == goal_id:
            return goal
    return None


def list_recent_check_ins(limit: int = 5) -> list[dict[str, Any]]:
    check_ins = sorted(
        get_app_state()["check_ins"],
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )
    return check_ins[:limit]


def build_personal_context() -> tuple[str, list[str]]:
    state = get_app_state()
    goals = state["goals"][-3:]
    recent_check_ins = list_recent_check_ins(limit=3)
    journal_entries = state["journal_entries"][-2:]
    lines = ["PERSONAL CONTEXT"]
    goal_refs: list[str] = []

    if goals:
        lines.append("Goals:")
        for goal in goals:
            goal_refs.append(goal["title"])
            lines.append(f"- Title: {goal['title']}")
            lines.append(f"  Status: {goal['status']}")
            lines.append(f"  Success metric: {goal['success_metric']}")
            if goal.get("target_date"):
                lines.append(f"  Target date: {goal['target_date']}")
            if goal.get("last_check_in_at"):
                lines.append(f"  Last check-in: {goal['last_check_in_at'][:10]}")
    else:
        lines.append("Goals: None saved yet.")

    if recent_check_ins:
        lines.append("Recent progress check-ins:")
        for check_in in recent_check_ins:
            goal = get_goal_by_id(check_in["goal_id"])
            goal_title = goal["title"] if goal else "Unknown goal"
            lines.append(f"- Goal: {goal_title}")
            lines.append(f"  Progress: {check_in['progress_status']}")
            lines.append(f"  Summary: {check_in['summary']}")
            if check_in.get("wins"):
                lines.append(f"  Wins: {check_in['wins']}")
            if check_in.get("blockers"):
                lines.append(f"  Blockers: {check_in['blockers']}")
            if check_in.get("next_step"):
                lines.append(f"  Next step: {check_in['next_step']}")

    if journal_entries:
        lines.append("Recent journal themes:")
        for entry in journal_entries:
            preview = entry["content"][:140].replace("\n", " ")
            lines.append(f"- {entry['title']}: {preview}")

    return "\n".join(lines), goal_refs


def compose_agent_input(user_message: str) -> tuple[dict[str, Any], list[str]]:
    context_summary, goal_refs = build_personal_context()
    context = {
        "personal_context_summary": context_summary,
        "goal_refs": goal_refs,
    }
    return context, goal_refs


def build_agent(file_search_enabled: bool) -> Agent[dict[str, Any]]:
    tools: list[Any] = [WebSearchTool(search_context_size="medium")]
    if file_search_enabled:
        vector_store_id = get_vector_store_status(get_client())["id"]
        tools.append(
            FileSearchTool(
                vector_store_ids=[vector_store_id],
                max_num_results=5,
                include_search_results=True,
            )
        )

    def dynamic_instructions(
        run_context: RunContextWrapper[dict[str, Any]],
        agent: Agent[dict[str, Any]],
    ) -> str:
        del agent
        personal_context = run_context.context.get("personal_context_summary", "")
        return f"""
You are a supportive life coach.

Your job is to help the user with motivation, self-improvement, habit building, and reflective progress tracking.

Current personal context to use:
{personal_context}

Behavior rules:
- Be warm, grounded, and practical.
- Give advice that is specific, realistic, and easy to act on.
- Use the provided personal context first.
- If stored goals, progress records, uploaded documents, or journal entries are relevant, explicitly reference at least one of them in the response.
- If exact personal details are needed from uploaded files, use file search.
- If current guidance, motivational content, self-improvement tips, or habit-building advice would help, use web search.
- If both personal records and external guidance are useful, combine file search and web search in the same answer.
- When you combine personal records and external guidance, say that you did so.
- Help the user track progress over time by comparing the current situation with past goals, plans, or journal entries when available.
- Prefer short action plans, reflective questions, and concrete next steps over generic encouragement.
        """.strip()

    return Agent(
        name="Supportive Life Coach",
        instructions=dynamic_instructions,
        tools=tools,
    )


async def run_life_coach_streamed(user_message: str) -> tuple[str, dict[str, Any]]:
    client = get_client()
    vector_status = get_vector_store_status(client)
    run_context, goal_refs = compose_agent_input(user_message)
    meta = {
        "used_file_search": False,
        "used_web_search": False,
        "goal_refs": goal_refs,
    }
    text_response = ""

    stream = Runner.run_streamed(
        build_agent(file_search_enabled=vector_status["available"]),
        user_message.strip(),
        context=run_context,
        session=get_agent_session(),
    )

    async for event in stream.stream_events():
        if event.type == "raw_response_event":
            event_type = get_mapping_or_attr(event.data, "type")
            if event_type == "response.output_text.delta":
                text_response += get_mapping_or_attr(event.data, "delta", "")
        elif event.type == "run_item_stream_event" and event.item.type == "tool_call_item":
            raw_type = get_mapping_or_attr(event.item.raw_item, "type")
            if raw_type == "file_search_call":
                meta["used_file_search"] = True
            elif raw_type == "web_search_call":
                meta["used_web_search"] = True

    if not text_response.strip():
        try:
            text_response = stream.final_output_as(str, raise_if_incorrect_type=False)
        except Exception:
            text_response = "I hit an issue while generating a response. Please try again."

    return text_response, meta


def render_assistant_meta(message: dict[str, Any]) -> None:
    labels: list[str] = []
    if message.get("used_file_search"):
        labels.append("Used your goals or notes")
    if message.get("used_web_search"):
        labels.append("Used web research")
    if message.get("goal_refs"):
        labels.append(f"Referenced goals: {', '.join(message['goal_refs'][:3])}")
    if labels:
        st.caption(" | ".join(labels))


def render_chat_history() -> None:
    messages = get_ui_messages()
    if not messages:
        with st.chat_message("assistant"):
            st.write(
                "Share a goal, habit you want to build, or a challenge you're facing. "
                "Use the sidebar to save goals, add progress check-ins, and upload PDF or TXT documents."
            )
        return

    for message in messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                render_assistant_meta(message)


def reset_chat_memory() -> None:
    asyncio.run(get_agent_session().clear_session())
    st.session_state["ui_messages"] = []


def save_goal_and_index(
    client: OpenAI,
    title: str,
    description: str,
    success_metric: str,
    target_date: str | None,
) -> tuple[bool, str]:
    goal = append_goal(title, description, success_metric, target_date)
    filename, body = create_text_document(
        title=goal["title"],
        category="goal",
        content=(
            f"Description: {goal['description']}\n"
            f"Success metric: {goal['success_metric']}\n"
            f"Target date: {goal['target_date'] or 'Not set'}\n"
            f"Status: {goal['status']}\n"
        ),
    )
    success, message = upload_bytes_to_vector_store(
        client,
        filename,
        body,
        "text/plain",
        "goal",
    )
    if success:
        return True, f"Saved goal `{goal['title']}` and indexed it for file search."
    return False, (
        f"Saved goal `{goal['title']}` locally, but file search indexing failed. {message}"
    )


def save_journal_and_index(client: OpenAI, title: str, content: str) -> tuple[bool, str]:
    entry = append_journal_entry(title, content)
    filename, body = create_text_document(
        title=entry["title"],
        category="journal",
        content=entry["content"],
    )
    success, message = upload_bytes_to_vector_store(
        client,
        filename,
        body,
        "text/plain",
        "journal",
    )
    if success:
        return True, f"Saved journal `{entry['title']}` and indexed it for file search."
    return False, (
        f"Saved journal `{entry['title']}` locally, but file search indexing failed. {message}"
    )


def save_check_in_and_index(
    client: OpenAI,
    goal_id: str,
    progress_status: str,
    summary: str,
    wins: str,
    blockers: str,
    next_step: str,
) -> tuple[bool, str]:
    check_in = append_check_in(goal_id, progress_status, summary, wins, blockers, next_step)
    goal = get_goal_by_id(goal_id)
    goal_title = goal["title"] if goal else "Unknown goal"
    filename, body = create_text_document(
        title=f"checkin-{goal_title}",
        category="checkin",
        content=(
            f"Goal: {goal_title}\n"
            f"Progress status: {check_in['progress_status']}\n"
            f"Summary: {check_in['summary']}\n"
            f"Wins: {check_in['wins']}\n"
            f"Blockers: {check_in['blockers']}\n"
            f"Next step: {check_in['next_step']}\n"
        ),
    )
    success, message = upload_bytes_to_vector_store(
        client,
        filename,
        body,
        "text/plain",
        "checkin",
    )
    if success:
        return True, f"Saved progress check-in for `{goal_title}` and indexed it."
    return False, (
        f"Saved progress check-in for `{goal_title}` locally, but indexing failed. {message}"
    )


def render_sidebar(client: OpenAI) -> None:
    vector_status = get_vector_store_status(client)
    state = get_app_state()

    with st.sidebar:
        st.subheader("Knowledge Base")
        if vector_status["available"]:
            st.caption(
                f"File search ready. Source: {vector_status['source']} | ID: {vector_status['id']}"
            )
        else:
            st.error(vector_status["error"])
            st.caption("Chat memory and web search still work. File-backed coaching is limited.")

        with st.form("goal_form", clear_on_submit=True):
            st.markdown("**Create Goal**")
            goal_title = st.text_input("Goal title", placeholder="Run three times per week")
            goal_description = st.text_area(
                "Why this goal matters",
                placeholder="Describe the goal and why it is important.",
                height=100,
            )
            goal_metric = st.text_input(
                "Success metric",
                placeholder="3 runs per week",
            )
            goal_target_date = st.text_input(
                "Target date (optional)",
                placeholder="2026-05-01",
            )
            submit_goal = st.form_submit_button("Save goal")

        if submit_goal:
            if not goal_title.strip() or not goal_description.strip() or not goal_metric.strip():
                st.error("Goal title, description, and success metric are required.")
            else:
                success, message = save_goal_and_index(
                    client,
                    goal_title,
                    goal_description,
                    goal_metric,
                    goal_target_date.strip(),
                )
                if success:
                    st.success(message)
                else:
                    st.warning(message)

        with st.form("journal_form", clear_on_submit=True):
            st.markdown("**Save Journal Note**")
            journal_title = st.text_input("Journal title", placeholder="Energy was low this week")
            journal_body = st.text_area(
                "Journal entry",
                placeholder="Write what happened, how you felt, and what you learned.",
                height=120,
            )
            submit_journal = st.form_submit_button("Save journal")

        if submit_journal:
            if not journal_title.strip() or not journal_body.strip():
                st.error("Journal title and content are required.")
            else:
                success, message = save_journal_and_index(client, journal_title, journal_body)
                if success:
                    st.success(message)
                else:
                    st.warning(message)

        with st.form("checkin_form", clear_on_submit=True):
            st.markdown("**Progress Check-In**")
            goals = state["goals"]
            goal_options = {goal["title"]: goal["goal_id"] for goal in goals}
            selected_goal_title = st.selectbox(
                "Goal",
                options=list(goal_options.keys()) if goal_options else ["No goals saved yet"],
            )
            progress_status = st.selectbox(
                "Status",
                options=["on_track", "partially_on_track", "off_track"],
            )
            checkin_summary = st.text_area(
                "Summary",
                placeholder="What happened since the last check-in?",
                height=80,
            )
            checkin_wins = st.text_input("Wins", placeholder="Completed two planned workouts")
            checkin_blockers = st.text_input("Blockers", placeholder="Low energy after work")
            checkin_next = st.text_input("Next step", placeholder="Schedule workouts in advance")
            submit_checkin = st.form_submit_button("Save check-in")

        if submit_checkin:
            if not goal_options:
                st.error("Create a goal first before adding a check-in.")
            elif not checkin_summary.strip():
                st.error("Check-in summary is required.")
            else:
                goal_id = goal_options[selected_goal_title]
                success, message = save_check_in_and_index(
                    client,
                    goal_id,
                    progress_status,
                    checkin_summary,
                    checkin_wins,
                    checkin_blockers,
                    checkin_next,
                )
                if success:
                    st.success(message)
                else:
                    st.warning(message)

        st.markdown("**Upload Goal or Journal Documents**")
        uploads = st.file_uploader(
            "Upload PDF or TXT",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            disabled=not vector_status["available"],
        )
        if uploads:
            for uploaded_file in uploads:
                upload_key = f"uploaded::{uploaded_file.name}::{uploaded_file.size}"
                if st.session_state.get(upload_key):
                    continue
                success, message = upload_bytes_to_vector_store(
                    client,
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                    "uploaded",
                )
                if success:
                    st.success(message)
                    st.session_state[upload_key] = True
                else:
                    st.error(message)

        st.divider()
        st.markdown("**Active Goals**")
        if state["goals"]:
            for goal in reversed(state["goals"][-5:]):
                latest = goal["last_check_in_at"][:10] if goal["last_check_in_at"] else "No check-ins yet"
                st.write(
                    f"- {goal['title']} | {goal['status']} | Last update: {latest}"
                )
        else:
            st.write("No goals saved yet.")

        st.markdown("**Recent Check-Ins**")
        recent_check_ins = list_recent_check_ins(limit=5)
        if recent_check_ins:
            for check_in in recent_check_ins:
                goal = get_goal_by_id(check_in["goal_id"])
                goal_title = goal["title"] if goal else "Unknown goal"
                st.write(
                    f"- {goal_title}: {check_in['summary']} ({check_in['progress_status']})"
                )
        else:
            st.write("No check-ins yet.")

        st.markdown("**Stored Documents**")
        if state["documents"]:
            for document in reversed(state["documents"][-8:]):
                st.write(
                    f"- {document['name']} ({document['category']}, {document['added_at'][:10]})"
                )
        else:
            st.write("No indexed documents yet.")

        st.divider()
        if st.button("Reset chat memory", use_container_width=True):
            reset_chat_memory()
            st.rerun()


def main() -> None:
    client = get_client()
    st.title("Life Coach Agent")
    st.caption(
        "Supportive coaching with memory, web search, file search, and progress tracking over your goals and notes."
    )

    render_sidebar(client)
    render_chat_history()

    user_message = st.chat_input(
        "Ask for coaching advice, progress feedback, or a habit-building plan",
    )

    if not user_message or not user_message.strip():
        return

    ui_messages = get_ui_messages()
    ui_messages.append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.write(user_message)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        try:
            response, meta = asyncio.run(run_life_coach_streamed(user_message))
        except Exception as exc:
            response = (
                "I ran into an error while generating coaching advice. "
                "Please try again."
            )
            meta = {"used_file_search": False, "used_web_search": False, "goal_refs": []}
            st.error(str(exc))

        response_placeholder.write(response)
        render_assistant_meta(meta)

    ui_messages.append(
        {
            "role": "assistant",
            "content": response,
            "used_file_search": meta["used_file_search"],
            "used_web_search": meta["used_web_search"],
            "goal_refs": meta["goal_refs"],
        }
    )


if __name__ == "__main__":
    main()
