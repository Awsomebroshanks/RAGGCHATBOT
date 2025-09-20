import gradio as gr
import os
import sqlite3
import pandas as pd
import shutil

DB_PATH = "user_data.db"
DOCS_FOLDER = "docs"
LOGO_PATH = "Ampcus-Logo.png"

# Path to your local Chroma DB folder (adjust if different)
CHROMA_DB_FOLDER = "chroma_db"

os.makedirs(DOCS_FOLDER, exist_ok=True)
os.makedirs(CHROMA_DB_FOLDER, exist_ok=True)

def load_sessions():
    if not os.path.exists(DB_PATH):
        return pd.DataFrame({"Info": ["Database file not found."]})
    try:
        conn = sqlite3.connect(DB_PATH)
        query = """
            SELECT id, user_id, ip, contact_info, chat_summary, overall_analysis, timestamp 
            FROM user_sessions 
            ORDER BY timestamp DESC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]})

def list_docs():
    files = []
    for file in os.listdir(DOCS_FOLDER):
        full_path = os.path.join(DOCS_FOLDER, file)
        if os.path.isfile(full_path):
            files.append((file, full_path))
    return files

def upload_file(files):
    if not files:
        return "No files uploaded."
    saved_files = []
    for file in files:
        dest = os.path.join(DOCS_FOLDER, os.path.basename(file.name))
        shutil.copy(file.name, dest)
        saved_files.append(os.path.basename(file.name))
    return f"Uploaded: {', '.join(saved_files)}"

css = """
.logo-col {
    display: flex;
    justify-content: center;
    align-items: center;
}
.logo-img {
    max-width: 200px;
    height: auto;
}
"""

with gr.Blocks(css=css) as admin_panel:

    with gr.Row():
        with gr.Column(scale=8, min_width=600):
            gr.Markdown("## 🔒 Admin Panel - User Sessions & Documents")
        with gr.Column(scale=2, min_width=100, elem_classes=["logo-col"]):
            gr.Image(value=LOGO_PATH, show_label=False, interactive=False, elem_classes=["logo-img"])

    with gr.Tab("🗂 User Sessions"):
        df_sessions = load_sessions()
        session_table = gr.Dataframe(value=df_sessions, headers=list(df_sessions.columns), interactive=False, wrap=True)
        refresh_btn = gr.Button("Refresh Sessions")

        # When refresh_btn clicked, reload data from DB and update session_table
        def refresh_sessions():
            return load_sessions()

        refresh_btn.click(refresh_sessions, inputs=None, outputs=session_table)

    with gr.Tab("📁 Documents"):
        doc_files = list_docs()
        for file_name, path in doc_files:
            with gr.Row():
                gr.Textbox(value=file_name, label="Document", interactive=False)
                gr.File(value=path, label="Download", interactive=False)

        gr.Markdown("### Upload New Document(s)")
        file_upload = gr.File(file_types=[".txt", ".pdf", ".docx", ".csv"], file_count="multiple", label="Upload files")
        upload_status = gr.Textbox(interactive=False, label="Upload status")
        file_upload.change(upload_file, inputs=file_upload, outputs=upload_status)

admin_panel.launch(share=True)
