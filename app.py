import os
import re
import hashlib
import json
import datetime
import sqlite3
import uuid
from collections import defaultdict
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from transformers import pipeline
import gradio as gr
import openai

# ========== Setup Directories ==========
print("[Init] Creating necessary directories if not exist...")
os.makedirs("db", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("summaries", exist_ok=True)

# ========== SQLite Setup ==========
print("[Init] Setting up SQLite DB...")
db_conn = sqlite3.connect("user_data.db", check_same_thread=False)
db_cursor = db_conn.cursor()
db_cursor.execute('''
CREATE TABLE IF NOT EXISTS user_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    ip TEXT,
    contact_info TEXT,
    chat_summary TEXT,
    full_chat TEXT,
    chat_history TEXT,
    overall_analysis TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
''')
db_conn.commit()
print("[Init] SQLite DB ready.")

# ========== OpenAI Client ==========
print("[Init] Setting up OpenAI client...")
client = openai.OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key="INSERT GROK API KEY HERE"
)
print("[Init] OpenAI client ready.")

# ========== Sentiment Analysis Setup ==========
print("[Init] Setting up sentiment analysis pipeline...")
sentiment_analyzer = pipeline("sentiment-analysis")
print("[Init] Sentiment pipeline ready.")

# Helper: chunk text into <=512 char chunks, splitting at sentence boundaries
def chunk_text(text, max_length=512):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_length:
            current_chunk += " " + sentence if current_chunk else sentence
        else:
            chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def analyze_sentiment(text):
    if not text.strip():
        return "Neutral"
    
    chunks = chunk_text(text)
    scores = []

    for chunk in chunks:
        results = sentiment_analyzer(chunk)
        if results and len(results) > 0:
            score = results[0]['score'] if results[0]['label'] == "POSITIVE" else -results[0]['score']
            scores.append(score)
    
    if not scores:
        return "Neutral"
    
    avg_score = sum(scores) / len(scores)
    overall_label = "POSITIVE" if avg_score >= 0 else "NEGATIVE"
    return f"{overall_label} ({abs(avg_score):.2f})"

# ========== Document Loading ==========
def load_documents(folder_path="docs"):
    print("[Docs] Loading documents from folder:", folder_path)
    documents = []
    for fn in os.listdir(folder_path):
        if fn.endswith(".txt"):
            print(f"[Docs] Loading document: {fn}")
            loader = TextLoader(os.path.join(folder_path, fn), encoding="utf-8")
            documents.extend(loader.load())
    print(f"[Docs] Loaded {len(documents)} documents.")
    return documents

def chunk_documents(documents):
    print("[Docs] Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"[Docs] Created {len(chunks)} chunks.")
    return chunks

def build_vectorstore(chunks, persist_dir="db"):
    print("[Vectordb] Building vector store...")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir
    )
    vectordb.persist()
    print("[Vectordb] Vector store built and persisted.")
    return vectordb

def load_vectorstore(persist_dir="db"):
    print("[Vectordb] Loading existing vector store...")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=persist_dir, embedding_function=embedding_model)
    print("[Vectordb] Vector store loaded.")
    return vectordb

# ========== Build Vector Store ==========
print("[Init] Starting vector store setup...")
documents = load_documents()
if not os.path.exists("db") or not os.listdir("db"):
    print("[Init] No vector store found, building new one...")
    chunks = chunk_documents(documents)
    vectorstore = build_vectorstore(chunks)
else:
    print("[Init] Vector store exists, loading...")
    vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("[Init] Vector store ready for retrieval.")

# ========== Prompt & Answering ==========
def build_prompt(question, docs, history):
    context_section = ""
    if docs:
        context_section += "Here is some context from documents:\n"
        for i, doc in enumerate(docs):
            context_section += f"[{i+1}] {doc.page_content.strip()}\n\n"

    chat_history_section = ""
    if history:
        chat_history_section += "Here is the conversation so far:\n"
        for turn in history[-6:]:
            chat_history_section += f"{turn['role'].capitalize()}: {turn['content']}\n"

    return (
        "You are a helpful assistant. Use the following conversation and document context to answer naturally.\n\n"
        f"{context_section}{chat_history_section}\nUser: {question}\nAssistant:"
    )

def generate_answer_with_groq(prompt):
    print("[LLM] Sending prompt to Groq LLM...")
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=300
    )
    answer = response.choices[0].message.content.strip()
    print("[LLM] Received response from Groq LLM.")
    return answer

# ========== Chat Session Lookup ==========
def find_last_session_by_ip(user_ip):
    print(f"[DB] Looking up last session for IP: {user_ip}")
    db_cursor.execute("""
        SELECT id, user_id, chat_summary, chat_history, overall_analysis, timestamp FROM user_sessions
        WHERE ip = ?
        ORDER BY timestamp DESC
        LIMIT 1
    """, (user_ip,))
    row = db_cursor.fetchone()
    if row:
        session_id, user_id, chat_summary, chat_history_json, overall_analysis, timestamp = row
        try:
            chat_history = json.loads(chat_history_json) if chat_history_json else []
        except Exception as e:
            print(f"[DB] Error loading chat history JSON: {e}")
            chat_history = []
        print(f"[DB] Found session ID {session_id} from {timestamp}")
        return {
            "session_id": session_id,
            "user_id": user_id,
            "chat_summary": chat_summary,
            "chat_history": chat_history,
            "overall_analysis": overall_analysis,
            "timestamp": timestamp
        }
    print("[DB] No previous session found.")
    return None

# ========== Chatbot Core ==========
def get_client_ip(request: gr.Request):
    xfwd = request.headers.get('x-forwarded-for')
    return xfwd.split(',')[0] if xfwd else request.client.host or "anonymous"

def get_or_create_user_id(request: gr.Request):
    user_id = request.cookies.get("user_id")
    if not user_id:
        user_id = str(uuid.uuid4())
    return user_id

new_session_flags = {}

def chatbot(user_message, history, end_session, contact_info, request: gr.Request):
    print("=== Chatbot called ===")
    user_ip = get_client_ip(request)
    print(f"User IP: {user_ip}")
    user_id = get_or_create_user_id(request)
    print(f"User ID: {user_id}")

    if user_id not in new_session_flags:
        new_session_flags[user_id] = False
        print("New user session flag initialized.")

    # Track current session IDs per user so we know whether to update or insert
    if not hasattr(chatbot, "current_session_ids"):
        chatbot.current_session_ids = {}

    if history and new_session_flags.get(user_id, False):
        new_session_flags[user_id] = False
        print("Resetting new session flag due to existing history.")

    if not history:
        print("No history found, checking last session by IP...")
        last_session = find_last_session_by_ip(user_ip)
        if last_session and not new_session_flags[user_id]:
            print(f"Last session found with timestamp {last_session['timestamp']}")
            if user_message.lower().strip() == "new":
                new_session_flags[user_id] = True
                chatbot.current_session_ids[user_id] = None
                print("User requested new session.")
                new_history = [{"role": "assistant", "content": "Starting a new conversation. How can I help you today?"}]
                return new_history, new_history, False, ""

            elif user_message.lower().strip() == "continue":
                history = last_session["chat_history"]
                chatbot.current_session_ids[user_id] = None  # force new DB insert on next save
                print("User requested to continue previous session (starting new DB session record).")
                return history, history, False, ""

            else:
                prompt_text = (
                    f"Welcome back! We found your previous chat from {last_session['timestamp']}.\n"
                    f"Summary: {last_session['chat_summary']}\n\n"
                    "Would you like to continue that conversation or start a new one? Please reply with 'continue' or 'new'."
                )
                print("Prompting user to continue or start new session.")
                return [{"role": "assistant", "content": prompt_text}], [], False, ""

    # === FIX 1: Handle session end, save once, then RETURN ===
    if user_message.lower().strip() in ["no", "nope", "nah", "done"]:
        print("User indicated end of session, summarizing (no DB save)...")
        full_chat = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history])
        print("Full chat compiled.")
        summary_prompt = f"Summarize this conversation:\n{full_chat}\nSummary:"
        summary_text = generate_answer_with_groq(summary_prompt)
        print(f"Summary generated: {summary_text[:60]}...")

        sentiment = analyze_sentiment(full_chat)
        print(f"Sentiment analyzed: {sentiment}")

        sentiment = analyze_sentiment(full_chat)
        print(f"Sentiment analyzed: {sentiment}")

        history_json = json.dumps(history)
        try:
            db_cursor.execute("""
                INSERT INTO user_sessions (user_id, ip, contact_info, chat_summary, full_chat, chat_history, overall_analysis)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, user_ip, contact_info, summary_text, full_chat, history_json, sentiment))
            db_conn.commit()
            print("Session saved to DB (insert).")
        except Exception as e:
            print(f"Error saving session to DB: {e}")

        chatbot.current_session_ids[user_id] = None  # Reset session tracking after end

        summary_only = [{"role": "assistant", "content": f"Thanks for chatting! Here's a summary:\n\n{summary_text}\n\nSentiment: {sentiment}"}]
        return summary_only, summary_only, True, ""  # <== Important: return here to avoid double saving

    print("Fetching relevant documents...")
    docs = retriever.get_relevant_documents(user_message)
    print(f"Retrieved {len(docs)} documents.")

    prompt = build_prompt(user_message, docs, history)
    print("Built prompt for LLM.")

    answer = generate_answer_with_groq(prompt)
    print(f"Received answer from LLM: {answer[:60]}...")

    # === FIX 2: Avoid duplicate closing prompt ===
    closing_prompt = "Any more questions? If not, reply with 'no'."
    history.append({"role": "user", "content": user_message})

    if closing_prompt in answer:
        history.append({"role": "assistant", "content": answer})
    else:
        history.append({"role": "assistant", "content": answer})
        history.append({"role": "assistant", "content": closing_prompt})

    print("Updated chat history with new Q&A.")

    full_chat = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history])
    print("Compiled full chat for summary.")

    summary_prompt = f"Summarize this conversation so far:\n{full_chat}\nSummary:"
    summary_text = generate_answer_with_groq(summary_prompt)
    print(f"Updated summary generated: {summary_text[:60]}...")

    sentiment = analyze_sentiment(full_chat)
    print(f"Updated sentiment analyzed: {sentiment}")

    history_json = json.dumps(history)

    last_session_id = chatbot.current_session_ids.get(user_id)

    if last_session_id:
        try:
            db_cursor.execute("""
                UPDATE user_sessions SET
                    chat_summary = ?,
                    full_chat = ?,
                    chat_history = ?,
                    contact_info = ?,
                    overall_analysis = ?,
                    timestamp = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (summary_text, full_chat, history_json, contact_info, sentiment, last_session_id))
            db_conn.commit()
            print(f"Session updated in DB with id {last_session_id}.")
        except Exception as e:
            print(f"Error updating session in DB: {e}")
    else:
        try:
            db_cursor.execute("""
                INSERT INTO user_sessions (user_id, ip, contact_info, chat_summary, full_chat, chat_history, overall_analysis)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, user_ip, contact_info, summary_text, full_chat, history_json, sentiment))
            db_conn.commit()
            new_id = db_cursor.lastrowid
            chatbot.current_session_ids[user_id] = new_id
            print(f"New session inserted in DB with id {new_id}.")
        except Exception as e:
            print(f"Error inserting new session in DB: {e}")

    print("=== Chatbot processing complete ===")
    return history, history, False, ""

# ========== Gradio Interface ==========
with gr.Blocks(
    js="""
        function() {
            let uid = localStorage.getItem('user_id');
            if (!uid) {
                uid = self.crypto.randomUUID();
                localStorage.setItem('user_id', uid);
            }
            document.cookie = "user_id=" + uid + "; path=/";
        }
    """,
    css="""
        body {
            font-family: 'Segoe UI', sans-serif !important;
            font-size: 22px !important;
        }

        * {
            font-size: 22px !important;
        }

        textarea,
        input[type="text"],
        input[type="email"],
        input[type="tel"] {
            font-size: 22px !important;
        }

        .chatbox, .chatbot {
            font-size: 24px !important;
            line-height: 1.6 !important;
        }

        .message,
        .chat-message,
        .message.user,
        .message.bot {
            font-size: 24px !important;
        }

        .message pre {
            font-size: 20px !important;
        }
    """
) as demo:
    with gr.Row():
        with gr.Column(scale=2, min_width=100):
            gr.Image(value="Ampcus-Logo.png", interactive=False, show_label=False)
        with gr.Column(scale=8, min_width=600):
            gr.Markdown("## AMPCUS RAG Chatbot")

    chatbot_state = gr.State([])
    end_session_state = gr.State(False)
    contact_box = gr.Textbox(label="📬 Optional: Enter Email or Phone Number", placeholder="user@example.com or +1234567890", lines=1)
    chatbot_ui = gr.Chatbot(label="Chat", height=550, type="messages")

    with gr.Group() as input_group:
        txt = gr.Textbox(placeholder="Type your question and press Enter or click Send", lines=1)
        send_btn = gr.Button("Send")
        clear_btn = gr.Button("Clear Chat")

    txt.submit(chatbot, inputs=[txt, chatbot_state, end_session_state, contact_box], outputs=[chatbot_ui, chatbot_state, end_session_state, txt])
    send_btn.click(chatbot, inputs=[txt, chatbot_state, end_session_state, contact_box], outputs=[chatbot_ui, chatbot_state, end_session_state, txt])
    clear_btn.click(lambda: ([], False, ""), outputs=[chatbot_ui, end_session_state, txt])

    def toggle_input_visibility(end_session):
        return gr.update(visible=not end_session)

    end_session_state.change(toggle_input_visibility, inputs=end_session_state, outputs=input_group)

    print("[Gradio] Launching app...")
    demo.launch(share=True, show_api=False)


# ========== Flask API ==========
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

class DummyRequest:
    def __init__(self):
        self.headers = {}
        self.cookies = {}
        self.client = type('Client', (), {"host": "127.0.0.1"})()

@app.route("/chat", methods=["POST"])
def chat_api():
    data = request.json
    message = data.get("message", "")
    history = data.get("history", [])
    contact_info = data.get("contact_info", "")

    dummy_request = DummyRequest()
    chat_history, new_history, end_session, _ = chatbot(message, history, False, contact_info, dummy_request)

    return jsonify({
        "history": chat_history,
        "end_session": end_session
    })

if __name__ == "__main__":
    print("[Flask] Starting Flask server on port 5000...")
    app.run(host="0.0.0.0", port=5000)
