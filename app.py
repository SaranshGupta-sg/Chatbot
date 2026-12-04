
import os 
import uuid 
import hashlib 

import pandas as pd 
import streamlit as st 

# 1. CONFIGURATION

# Folder where uploaded datasets are saved
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads") 

os.makedirs(UPLOAD_DIR, exist_ok=True) 

# st.set_page_config() sets the browser tab title and wide layout
st.set_page_config( 
    page_title="AutoML Chatbot", 
    layout="wide", 
) 

# Loading message for each (stage, button) pair
SPINNER_TEXT = { 
    ("upload", "start"): "Identifying the ML problem...", 
    ("problem_type", "yes"): "Running exploratory data analysis...", 
    ("eda", "yes"): "Preparing the feature engineering plan...", 
    ("eda", "no"): "Preparing the dataset...", 
    ("fe_plan", "yes"): "Applying feature engineering...", 
    ("fe_done", "yes"): "Training and comparing ML models...", 
    ("chat", "generate_code"): "Generating your Python ML pipeline...", 
} 

# 1.5. BACKEND INITIALIZATION

# get_backend(): imports backend.py only once (cached by Streamlit)
@st.cache_resource(show_spinner=False)
def get_backend():
    """Import the backend once and reuse it."""
    import backend as backend_module
    return backend_module


# If the backend fails to load, show the error and stop with st.stop()
try:
    backend = get_backend()
except Exception as error:
    st.title("Automated ML Workflow")
    st.error(f"Could not initialize the backend: {error}")
    st.info("Check that GROQ_API_KEY is set in your .env file.")
    st.stop()
    
    
# 2. SESSION STATE

# st.session_state keeps values when Streamlit reruns; thread_id identifies one chat
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "uploaded_file_path" not in st.session_state:
    st.session_state.uploaded_file_path = ""

if "uploaded_file_hash" not in st.session_state:
    st.session_state.uploaded_file_hash = ""

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = ""

if "preview_df" not in st.session_state:
    st.session_state.preview_df = None

if "target_column" not in st.session_state:
    st.session_state.target_column = ""


# 3. HELPER FUNCTIONS

# read_dataset(): loads the file with pd.read_csv() or pd.read_excel()
def read_dataset(file_path):
    """Read CSV or Excel data based on its extension."""
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".csv":
        return pd.read_csv(file_path)

    if extension in (".xlsx", ".xls"):
        return pd.read_excel(file_path)

    raise ValueError("Unsupported file format. Upload CSV or Excel.")


# save_uploaded_file(): saves the upload to disk and stores its details
def save_uploaded_file(uploaded_file):
    """Save an uploaded dataset only when its content changes."""
    file_bytes = uploaded_file.getvalue()
    # SHA-256 hash detects whether the same file was uploaded again
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if (
        st.session_state.uploaded_file_hash == file_hash
        and st.session_state.uploaded_file_path
        and os.path.isfile(st.session_state.uploaded_file_path)
    ):
        return st.session_state.uploaded_file_path

    original_name = os.path.basename(uploaded_file.name)
    extension = os.path.splitext(original_name)[1].lower()

    if extension not in (".csv", ".xlsx", ".xls"):
        raise ValueError("Please upload a CSV or Excel file.")

    # A unique filename prevents uploads from different sessions
    # from overwriting one another.
    saved_name = f"{uuid.uuid4().hex}_{original_name}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)

    with open(saved_path, "wb") as file:
        file.write(file_bytes)

    df = read_dataset(saved_path)

    if df.empty:
        os.remove(saved_path)
        raise ValueError("The uploaded dataset is empty.")

    st.session_state.uploaded_file_hash = file_hash
    st.session_state.uploaded_file_path = saved_path
    st.session_state.uploaded_file_name = original_name
    st.session_state.preview_df = df
    st.session_state.target_column = ""

    return saved_path


# run_backend(): sends a button click or typed text to backend.send()
def run_backend(command="", text=""):
    """Send a user action to the LangGraph backend."""
    thread_id = st.session_state.thread_id
    state = backend.get_thread_state(thread_id)
    stage = state.get("stage", "upload")

    spinner_text = SPINNER_TEXT.get(
        (stage, command),
        "Processing your request...",
    )

    with st.spinner(spinner_text):
        if command == "start":
            if not st.session_state.uploaded_file_path:
                st.error("Please upload a dataset first.")
                return

            if not st.session_state.target_column:
                st.error("Please select a target column.")
                return

            backend.send(
                thread_id,
                command="start",
                uploaded_file_path=st.session_state.uploaded_file_path,
                target_column=st.session_state.target_column,
            )

        elif command:
            backend.send(
                thread_id,
                command=command,
            )

        elif text.strip():
            backend.send(
                thread_id,
                text=text.strip(),
            )

    # st.rerun() refreshes the page to show the new reply
    st.rerun()


# 4. SIDEBAR

# Sidebar: new chat button and past conversations
with st.sidebar:
    st.title("AutoML Chatbot")

    st.divider()

    # New chat = new thread_id and empty session values
    if st.button("🆕 New Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.uploaded_file_path = ""
        st.session_state.uploaded_file_hash = ""
        st.session_state.uploaded_file_name = ""
        st.session_state.preview_df = None
        st.session_state.target_column = ""
        st.rerun()

    st.divider()
    st.subheader("💬 Past Conversations")

    try:
        # backend.retrieve_all_threads() returns all saved chats
        all_thread_ids = list(dict.fromkeys(backend.retrieve_all_threads()))
        past_thread_ids = [
            tid for tid in all_thread_ids
            if tid != st.session_state.thread_id
        ]

        if past_thread_ids:
            # Shows a readable title for each saved chat
            def conversation_label(tid):
                saved_state = backend.get_thread_state(tid)

                title = saved_state.get("chat_title", "").strip()

                # Fallback for older conversations
                if not title:
                    file_path = saved_state.get("uploaded_file_path", "")
                    target = saved_state.get("target_column", "")

                    if file_path and target:
                        dataset_name = os.path.splitext(
                            os.path.basename(file_path)
                        )[0]
                        title = f"{dataset_name} - {target}"
                    else:
                        title = f"Untitled Chat · {tid[:8]}"

                return title

            selected_thread = st.selectbox(
                "Saved chats",
                options=past_thread_ids,
                format_func=conversation_label,
                key="past_conversation_selector",
            )

            # Load the selected chat and its dataset preview
            if st.button("📂 Load Conversation", use_container_width=True):
                st.session_state.thread_id = selected_thread
                saved_state = backend.get_thread_state(selected_thread)
                saved_path = saved_state.get("uploaded_file_path", "") or ""

                st.session_state.uploaded_file_path = saved_path
                st.session_state.uploaded_file_hash = ""
                st.session_state.uploaded_file_name = (
                    os.path.basename(saved_path) if saved_path else ""
                )
                st.session_state.target_column = (
                    saved_state.get("target_column", "") or ""
                )

                if saved_path and os.path.isfile(saved_path):
                    try:
                        st.session_state.preview_df = read_dataset(saved_path)
                    except Exception:
                        st.session_state.preview_df = None
                else:
                    st.session_state.preview_df = None

                st.rerun()
        else:
            st.caption("No past conversations found yet.")
    except Exception as error:
        st.caption(f"Could not load conversation list: {error}")

    current_chat_state = backend.get_thread_state(
        st.session_state.thread_id
    )

    current_chat_title = (
        current_chat_state.get("chat_title") or "New Chat"
    )

    st.caption(f"Current Chat: **{current_chat_title}**")
    st.caption(f"Chat ID: {st.session_state.thread_id[:8]}")


# 5. MAIN HEADER

# Main page heading
st.title("🤖 Automated ML Workflow")
st.write(
    "Upload your dataset and let the assistant guide you through "
    "the machine learning workflow."
)


# 6. DATASET UPLOAD

# backend.get_thread_state() tells which stage this chat is in
current_state = backend.get_thread_state(
    st.session_state.thread_id
)
current_stage = current_state.get("stage", "upload")

# Show upload controls before analysis starts. For a loaded conversation,
# show its saved dataset preview instead of asking the user to upload it again.
# After analysis starts, show the saved dataset in an expander
if current_stage != "upload":
    saved_dataset_path = current_state.get("uploaded_file_path", "") or ""
    if saved_dataset_path and os.path.isfile(saved_dataset_path):
        try:
            saved_df = read_dataset(saved_dataset_path)
            with st.expander("📂 Current Dataset", expanded=False):
                st.caption(
                    f"{os.path.basename(saved_dataset_path)} · "
                    f"{saved_df.shape[0]} rows × {saved_df.shape[1]} columns"
                )
                st.dataframe(saved_df.head(10), use_container_width=True)
                saved_target = current_state.get("target_column", "")
                if saved_target:
                    st.info(f"Target column: **{saved_target}**")
        except Exception as error:
            st.warning(f"Could not preview the saved dataset: {error}")

# Step 1: st.file_uploader() takes the CSV or Excel file
if current_stage == "upload":
    st.subheader("1. Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, XLSX and XLS.",
    )

    if uploaded_file is not None:
        try:
            save_uploaded_file(uploaded_file)

            df = st.session_state.preview_df

            st.success(
                f"Dataset loaded: {st.session_state.uploaded_file_name}"
            )

            st.subheader("Dataset Preview")

            # st.metric() shows rows, columns and missing values
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Rows", df.shape[0])

            with col2:
                st.metric("Columns", df.shape[1])

            with col3:
                st.metric(
                    "Missing Values",
                    int(df.isna().sum().sum()),
                )

            st.dataframe(
                df.head(10),
                use_container_width=True,
            )

            with st.expander("Column information"):
                column_info = pd.DataFrame({
                    "Column": df.columns.astype(str),
                    "Data Type": df.dtypes.astype(str).values,
                    "Missing Values": df.isna().sum().values,
                    "Unique Values": df.nunique(dropna=False).values,
                })

                st.dataframe(
                    column_info,
                    use_container_width=True,
                    hide_index=True,
                )

            # Step 2: choose the column the model should predict
            st.subheader("2. Select Target Column")

            target_options = df.columns.tolist()

            default_index = 0

            if (
                st.session_state.target_column in target_options
            ):
                default_index = target_options.index(
                    st.session_state.target_column
                )

            target_column = st.selectbox(
                "What do you want the model to predict?",
                options=target_options,
                index=default_index,
                key="target_selector",
            )

            st.session_state.target_column = target_column

            st.info(
                f"Selected target: **{target_column}**"
            )

            # "Start Analysis" starts the ML workflow
            if st.button(
                "🔍 Start Analysis",
                type="primary",
                use_container_width=True,
            ):
                run_backend(command="start")

        except Exception as error:
            st.error(f"Could not load the dataset: {error}")


# 7. CHAT HISTORY + CHRONOLOGICAL CODE DOWNLOAD

st.divider()
st.subheader("💬 AutoML Chat")

thread_id = st.session_state.thread_id
state = backend.get_thread_state(thread_id)
stage = state.get("stage", "upload")

# backend.get_chat_history() returns all messages of this chat
history = backend.get_chat_history(thread_id)

generated_code = state.get("generated_code", "")
generated_code_path = state.get("generated_code_path", "")


# render_generated_code(): shows the script with st.code() and a download button
def render_generated_code():
    """Render the generated code and download button."""
    st.divider()
    st.subheader("🐍 Generated Python Pipeline")

    st.success(
        "The standalone Python script has been generated."
    )

    st.write(
        "Review the generated script below. You can download it "
        "and run it separately from the chatbot."
    )

    with st.expander("View generated Python code", expanded=True):
        st.code(
            generated_code,
            language="python",
            line_numbers=True,
        )

    download_name = (
        os.path.basename(generated_code_path)
        if generated_code_path
        else "generated_ml_pipeline.py"
    )

    st.download_button(
        label="⬇️ Download Python Script",
        data=generated_code.encode("utf-8"),
        file_name=download_name,
        mime="text/x-python",
        type="primary",
        use_container_width=True,
        key=f"download_{thread_id}",
    )

    if generated_code_path:
        st.caption(
            f"Saved on server at: {generated_code_path}"
        )


# Find the latest successful code-generation message.
# Find the message after which the code should appear
code_message_indices = [
    index
    for index, message in enumerate(history)
    if (
        message["role"] == "assistant"
        and "Python code generated successfully" in message["content"]
    )
]

last_code_message_index = (
    code_message_indices[-1]
    if generated_code and code_message_indices
    else None
)

# Display chat messages in chronological order.
# st.chat_message() displays each message in order
for index, message in enumerate(history):
    role = message["role"]
    content = message["content"]

    with st.chat_message(role):
        st.markdown(content)

    # Insert the code section immediately after the message
    # that generated it, before any later questions and answers.
    if (
        generated_code
        and index == last_code_message_index
    ):
        render_generated_code()

# Fallback for older conversations without a matching
# code-generation message in their chat history.
if generated_code and last_code_message_index is None:
    render_generated_code()


# 8. STAGE-SPECIFIC BUTTONS

# backend.get_buttons() gives the buttons for the current stage
buttons = backend.get_buttons(thread_id)

if buttons:
    st.write("**Choose an action:**")

    button_columns = st.columns(len(buttons))

    for index, (label, command) in enumerate(buttons):
        with button_columns[index]:
            if st.button(
                label,
                key=f"action_{stage}_{command}",
                use_container_width=True,
            ):
                run_backend(command=command)


# 9. CHAT INPUT

# st.chat_input() lets the user type once analysis has started
if stage != "upload":
    user_text = st.chat_input(
        "Ask a question, request a prediction, or ask for Python code..."
    )

    if user_text:
        run_backend(text=user_text)
else:
    st.caption(
        "Upload a dataset, choose the target column and start the analysis "
        "to begin chatting."
    )


# 10. CURRENT WORKFLOW STATUS

# Sidebar status: stage, problem type and best model
with st.sidebar:
    st.divider()
    st.subheader("Current Status")

    latest_state = backend.get_thread_state(
        st.session_state.thread_id
    )
    latest_stage = latest_state.get("stage", "upload")

    st.write(f"**Stage:** `{latest_stage}`")

    if latest_state.get("problem_type"):
        st.write(
            f"**Problem:** {latest_state['problem_type']}"
        )

    if latest_state.get("best_model_name"):
        st.write(
            f"**Best model:** {latest_state['best_model_name']}"
        )

    if latest_state.get("generated_code_path"):
        st.write("**Python code:** Generated")
