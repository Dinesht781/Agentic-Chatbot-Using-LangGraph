from backend import (
    chatbot,
    get_all_threads,
    ingest_rag_document
)

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.types import Command

import streamlit as st
import uuid
import tempfile
import os


# Extract plain text from string or structured content blocks (e.g., Gemini responses)
def extract_text_content(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
        return "".join(parts)

    return ""


def record_tools_from_message(used_tools, message):
    """Collect unique tool names referenced by an AIMessage or ToolMessage in order."""
    candidates = []

    if isinstance(message, ToolMessage):
        tool_name = getattr(message, "name", None)
        if tool_name:
            candidates.append(tool_name)
    elif isinstance(message, AIMessage):
        for tool_call in getattr(message, "tool_calls", None) or ():
            if isinstance(tool_call, dict) and tool_call.get("name"):
                candidates.append(tool_call["name"])
        for tool_call in getattr(message, "tool_call_chunks", None) or ():
            if isinstance(tool_call, dict) and tool_call.get("name"):
                candidates.append(tool_call["name"])

    added = False
    for name in candidates:
        if name not in used_tools:
            used_tools.append(name)
            added = True
    return added


def render_tool_badges(tools, placeholder=None):
    """Render used tool names as compact highlighter badges."""
    if not tools:
        return

    badges = " ".join(f":yellow-badge[🔧 `{tool}`]" for tool in tools)
    if placeholder is not None:
        placeholder.markdown(badges)
    else:
        st.markdown(badges)


def stream_chat_events(graph_input, config, used_tools, tool_placeholder, status_box=None):
    """Stream assistant text chunks while updating tool badges in real time."""
    for message_chunk, _metadata in chatbot.stream(
        graph_input,
        config=config,
        stream_mode="messages",
    ):
        if record_tools_from_message(used_tools, message_chunk):
            render_tool_badges(used_tools, placeholder=tool_placeholder)

        if status_box is not None and isinstance(message_chunk, ToolMessage):
            tool_name = getattr(message_chunk, "name", "tool")
            status_box.update(
                label=f"🔧 Using `{tool_name}` …",
                state="running",
                expanded=True,
            )

        if isinstance(message_chunk, AIMessage):
            chunk_text = extract_text_content(message_chunk.content)
            if chunk_text:
                yield chunk_text


_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hii",
    "helo",
    "hola",
    "yo",
    "sup",
    "good morning",
    "good afternoon",
    "good evening",
}


def is_greeting(text):
    normalized = " ".join(text.lower().split()).strip("!.?,")
    return normalized in _GREETINGS


# Build a short, readable sidebar title from a conversation's topic message
def format_thread_title(text, max_len=36):
    cleaned = " ".join(text.split())
    if not cleaned:
        return "New conversation"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def get_thread_display(thread_id):
    """Return (short_title, full_topic_message) for a conversation thread."""
    titles = st.session_state.setdefault("thread_titles", {})
    if thread_id in titles:
        return titles[thread_id]

    try:
        messages = load_conversation(thread_id)
    except Exception:
        return ("New conversation", "")

    fallback_text = ""
    chosen_text = ""

    for message in messages:
        if isinstance(message, HumanMessage):
            raw_text = extract_text_content(message.content).strip()
            if not raw_text:
                continue
            if not fallback_text:
                fallback_text = raw_text
            if not is_greeting(raw_text):
                chosen_text = raw_text
                break

    topic_text = chosen_text or fallback_text
    if topic_text:
        display = (format_thread_title(topic_text), topic_text)
        titles[thread_id] = display
        return display

    return ("New conversation", "")


# Generate a unique thread ID for each new conversation
def generate_thread_id():
    return str(uuid.uuid4())


# Add a new thread ID to the conversation list
def add_thread(thread_id):

    # Prevent the same thread from being added multiple times
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Create a completely new chat conversation
def reset_chat():
    # If already on a fresh, unsaved empty conversation, do nothing
    if (
        st.session_state.get("thread_id") not in st.session_state.get("chat_threads", [])
        and not st.session_state.get("message_history")
        and st.session_state.get("pending_hitl") is None
    ):
        return

    # Generate and assign a new thread ID (added to history only once a message is sent)
    st.session_state["thread_id"] = generate_thread_id()

    # Clear the current chat messages from the UI
    st.session_state["message_history"] = []

    # ========================= HITL ADDED =========================
    # Clear any pending human approval request
    st.session_state["pending_hitl"] = None
    # =============================================================


# Load a previous conversation from the LangGraph checkpointer
def load_conversation(thread_id):

    # Get the saved state for the selected thread
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    # Return saved messages
    # Return an empty list if no messages are available
    return state.values.get("messages", [])


# ========================= HITL helper functions =========================

def get_pending_interrupt(thread_id):
    """
    Return the first unresolved LangGraph interrupt for a thread.

    Returns:
        The pending Interrupt object, or None.
    """

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # Read the current checkpoint state
        state_snapshot = chatbot.get_state(config)

        # Some LangGraph versions expose interrupts directly
        direct_interrupts = getattr(
            state_snapshot,
            "interrupts",
            ()
        ) or ()

        if direct_interrupts:
            return direct_interrupts[0]

        # Other LangGraph versions store interrupts inside tasks
        tasks = getattr(
            state_snapshot,
            "tasks",
            ()
        ) or ()

        for task in tasks:

            task_interrupts = getattr(
                task,
                "interrupts",
                ()
            ) or ()

            if task_interrupts:
                return task_interrupts[0]

    except Exception:

        # A newly created thread may not have a checkpoint yet
        return None

    return None


def save_pending_interrupt(thread_id, interrupt_object):
    """
    Save the pending interrupt information inside Streamlit state.
    """

    st.session_state["pending_hitl"] = {
        "thread_id": thread_id,
        "prompt": str(interrupt_object.value)
    }


def sync_pending_interrupt(thread_id):
    """
    Synchronize Streamlit HITL state with the LangGraph checkpoint.

    This allows a pending approval request to reappear after:
    - a Streamlit rerun
    - a browser refresh
    - switching between conversations
    """

    pending_interrupt = get_pending_interrupt(thread_id)

    if pending_interrupt is not None:

        save_pending_interrupt(
            thread_id,
            pending_interrupt
        )

    else:

        current_pending = st.session_state.get(
            "pending_hitl"
        )

        if (
            current_pending is not None
            and current_pending.get("thread_id") == thread_id
        ):
            st.session_state["pending_hitl"] = None


def resume_hitl_execution(decision):
    """
    Resume an interrupted LangGraph execution.

    Args:
        decision:
            "yes" approves the stock purchase.
            "no" rejects the stock purchase.
    """

    pending_hitl = st.session_state.get(
        "pending_hitl"
    )

    if not pending_hitl:

        st.warning(
            "There is no pending action to approve or reject."
        )

        return

    # Get the thread that originally triggered the interrupt
    interrupted_thread_id = pending_hitl["thread_id"]

    # The same thread ID must be used when resuming
    resume_config = {
        "configurable": {
            "thread_id": interrupted_thread_id
        },
        "metadata": {
            "thread_id": interrupted_thread_id
        },
        "run_name": "hitl_resume_trace",
    }

    try:

        # Display the resumed response
        with st.chat_message("assistant"):

            tool_placeholder = st.empty()
            used_tools = []

            status_holder = {
                "box": st.status(
                    "🔄 Resuming the requested action...",
                    expanded=True
                )
            }

            def resumed_ai_only_stream():
                yield from stream_chat_events(
                    Command(resume=decision),
                    resume_config,
                    used_tools,
                    tool_placeholder,
                    status_box=status_holder["box"],
                )

            # Display the streamed final answer
            resumed_ai_message = st.write_stream(
                resumed_ai_only_stream()
            )

            # Check whether another interrupt occurred
            next_interrupt = get_pending_interrupt(
                interrupted_thread_id
            )

            if next_interrupt is not None:

                save_pending_interrupt(
                    interrupted_thread_id,
                    next_interrupt
                )

                status_holder["box"].update(
                    label="⚠️ Another approval is required",
                    state="complete",
                    expanded=False
                )

            else:

                # No more pending approval
                st.session_state["pending_hitl"] = None

                status_holder["box"].update(
                    label="✅ Action completed",
                    state="complete",
                    expanded=False
                )

        # Save the assistant response in Streamlit UI history
        if resumed_ai_message:

            st.session_state["message_history"].append({
                "role": "assistant",
                "content": resumed_ai_message,
                "tools": used_tools,
            })

        # Rerun so the response appears in normal chat order
        st.rerun()

    except Exception as error:

        st.error(
            f"Could not resume the requested action: {error}"
        )


# ========================= Page configuration =========================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖"
)

# Display the main application title
st.title("Agentic Chatbot with LangGraph")


# Create message_history when the app runs for the first time
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Create a thread ID when the app runs for the first time
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# Create a list for storing all conversation thread IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()


# Cache readable sidebar titles keyed by thread_id
if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}


# ========================= HITL ADDED =========================

# Store the currently pending human approval request
if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

# =============================================================


# ========================= HITL ADDED =========================

# Recover pending approval after page refresh or rerun
sync_pending_interrupt(
    st.session_state["thread_id"]
)

# =============================================================


# ========================= Sidebar threading feature =========================

# Keep the New Chat button above the My Conversations section
if st.sidebar.button("New Chat", use_container_width=True):

    # Reset the current chat and start a fresh empty thread
    reset_chat()

    # Rerun the Streamlit app to update the interface
    st.rerun()

# Display the sidebar section heading
st.sidebar.title("My Conversations")


if not st.session_state["chat_threads"]:
    st.sidebar.caption("No past conversations yet.")


# Display all saved conversation threads in reverse order
# This shows the newest conversation first
for thread_id in st.session_state["chat_threads"][::-1]:

    title, full_prompt = get_thread_display(thread_id)
    is_current_thread = thread_id == st.session_state["thread_id"]

    # Create one sidebar button for every conversation
    if st.sidebar.button(
        title,
        key=thread_id,
        help=full_prompt or None,
        type="primary" if is_current_thread else "secondary",
        use_container_width=True,
    ):

        # Set the selected thread as the current thread
        st.session_state["thread_id"] = thread_id

        # Load the messages saved under the selected thread
        messages = load_conversation(thread_id)

        # Temporary list for converting LangChain messages
        # into Streamlit's required message format
        temp_messages = []
        pending_tools = []

        # Loop through all saved messages
        for message in messages:

            # Check whether the message was sent by the user
            if isinstance(message, HumanMessage):
                pending_tools = []
                temp_messages.append({
                    "role": "user",
                    "content": extract_text_content(message.content)
                })

            # Track tools from tool-call AIMessages or ToolMessages
            elif isinstance(message, ToolMessage):
                record_tools_from_message(pending_tools, message)

            # Check whether the message was sent by the AI
            elif isinstance(message, AIMessage):
                record_tools_from_message(pending_tools, message)
                content = extract_text_content(message.content)
                if not content:
                    continue

                temp_messages.append({
                    "role": "assistant",
                    "content": content,
                    "tools": pending_tools,
                })
                pending_tools = []

            # Ignore other message types
            else:
                continue

        # Replace the current UI history with the selected conversation
        st.session_state["message_history"] = temp_messages

        # ========================= HITL ADDED =========================

        # Restore any pending approval for this conversation
        sync_pending_interrupt(thread_id)

        # =============================================================

        # Rerun the application to display the loaded messages
        st.rerun()


# ========================= Main chat interface =========================

# Display all messages from the currently selected conversation
for message in st.session_state["message_history"]:

    # Create either a user chat bubble or assistant chat bubble
    with st.chat_message(message["role"]):

        # Display the message content
        if message["role"] == "assistant":
            render_tool_badges(message.get("tools", []))
            st.markdown(message["content"])
        else:
            st.text(message["content"])


# ========================= HITL approval interface =========================

# Get the currently pending approval request
pending_hitl = st.session_state.get(
    "pending_hitl"
)

# Check whether the pending approval belongs to
# the currently selected conversation
current_thread_has_pending_hitl = (
    pending_hitl is not None
    and pending_hitl.get("thread_id")
    == st.session_state["thread_id"]
)


# Display approval controls
if current_thread_has_pending_hitl:

    st.warning(
        "🧑 Human approval required\n\n"
        f"{pending_hitl['prompt']}"
    )

    approve_column, reject_column = st.columns(2)

    # Approve button
    with approve_column:

        if st.button(
            "✅ Approve Purchase",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True
        ):

            # Send "yes" back to interrupt()
            resume_hitl_execution("yes")

    # Reject button
    with reject_column:

        if st.button(
            "❌ Reject Purchase",
            key=f"reject_{st.session_state['thread_id']}",
            use_container_width=True
        ):

            # Send "no" back to interrupt()
            resume_hitl_execution("no")


# ========================= Fixed chat input with PDF upload =========================

# Keep st.chat_input directly in the main body.
# This keeps it fixed at the bottom of the screen.
#
# accept_file=True adds the attachment button inside the chat input.
# file_type=["pdf"] allows PDF files only.
submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"],

    # Disable input while waiting for human approval
    disabled=current_thread_has_pending_hitl
)


# Default user input value
user_input = None


# Process the submitted text and PDF
if submission:

    # Get the text entered by the user
    user_input = submission.text

    # Get the uploaded files
    # This is always a list when accept_file is enabled
    uploaded_files = submission.files

    # Process the uploaded PDF if one was attached
    if uploaded_files:

        uploaded_pdf = uploaded_files[0]

        # Store the temporary file path
        temporary_file_path = None

        try:

            # Save the uploaded PDF as a temporary local file
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temporary_file:

                temporary_file.write(
                    uploaded_pdf.getvalue()
                )

                temporary_file_path = temporary_file.name

            # Call the existing backend RAG ingestion function
            with st.spinner(
                f"Processing {uploaded_pdf.name}..."
            ):

                ingest_rag_document(
                    temporary_file_path
                )

            # Display PDF processing confirmation
            st.toast(
                f"{uploaded_pdf.name} processed successfully.",
                icon="✅"
            )

        except Exception as error:

            # Display PDF processing error
            st.error(
                f"PDF processing failed: {error}"
            )

        finally:

            # Delete the temporary PDF after indexing
            if (
                temporary_file_path
                and os.path.exists(temporary_file_path)
            ):
                os.remove(temporary_file_path)


# Run this block after the user submits a text message
if user_input:

    current_thread_id = st.session_state["thread_id"]
    add_thread(current_thread_id)
    existing_display = st.session_state["thread_titles"].get(current_thread_id)
    should_refresh_sidebar = (
        existing_display is None
        or (is_greeting(existing_display[1]) and not is_greeting(user_input))
    )
    if should_refresh_sidebar:
        st.session_state["thread_titles"][current_thread_id] = (
            format_thread_title(user_input),
            user_input.strip(),
        )

    # Save the user's message in Streamlit session state
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    # Display the user's message in the chat interface
    with st.chat_message("user"):
        st.text(user_input)

    # Pass the current thread ID to LangGraph
    # LangGraph uses this ID to save and retrieve conversation memory
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_trace",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):

        tool_placeholder = st.empty()
        used_tools = []

        def ai_only_stream():
            yield from stream_chat_events(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                CONFIG,
                used_tools,
                tool_placeholder,
            )

            # ========================= HITL ADDED =========================

            # interrupt() pauses the graph without returning
            # a completed ToolMessage.
            #
            # Inspect the saved checkpoint after streaming ends.
            pending_interrupt = get_pending_interrupt(
                st.session_state["thread_id"]
            )

            if pending_interrupt is not None:

                # Save the interrupt for displaying approval buttons
                save_pending_interrupt(
                    st.session_state["thread_id"],
                    pending_interrupt
                )

                yield (
                    "\n\n⚠️ This stock purchase requires your approval. "
                    "Use the Approve Purchase or Reject Purchase "
                    "button below."
                )

            # =============================================================

        ai_message = st.write_stream(
            ai_only_stream()
        )

    # Save the complete assistant response in Streamlit session state
    if ai_message:
        st.session_state["message_history"].append({
            "role": "assistant",
            "content": ai_message,
            "tools": used_tools,
        })

    # ========================= HITL ADDED =========================

    # Approval controls are rendered earlier in the script.
    # Rerun so they appear immediately after interrupt(), or to update
    # the sidebar title right after a thread's first message.
    has_pending_hitl = (
        st.session_state.get("pending_hitl") is not None
        and st.session_state["pending_hitl"].get("thread_id")
        == st.session_state["thread_id"]
    )
    if has_pending_hitl or should_refresh_sidebar:
        st.rerun()

    # =============================================================