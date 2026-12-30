
import os
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from werkzeug.utils import secure_filename

# Load environment variables
load_dotenv()

# Create Flask application
app = Flask(__name__)

# Secret key for session
app.secret_key = os.getenv("FLASK_SECRET_KEY")

app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Get Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing in .env file")

if not app.secret_key:
    raise ValueError("FLASK_SECRET_KEY is missing in .env file")

# Connect to Groq
client = Groq(api_key=api_key)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Chat API
@app.route("/chat", methods=["POST"])
def chat():

    try:
        data = request.get_json()

        user_message = data.get("message", "").strip()

        if not user_message:
            return jsonify({"error": "Please enter a message"}), 400

        # Get previous conversation
        messages = session.get("messages", [])

        # Add user message
        messages.append({
            "role": "user",
            "content": user_message
        })

        # Keep recent 20 messages
        messages = messages[-20:]
        pdf_context = session.get("pdf_context", "")

        if pdf_context:
            api_messages = [
                {
                    "role": "system",
                    "content": (
                        "Use the following PDF context to answer the user's questions. "
                        "If the answer is not in the context, say that it is not found "
                        "in the uploaded PDF.\n\n"
                        f"{pdf_context}"
                    )
                },
                *messages
            ]
        else:
            api_messages = messages

        # Send message to Groq
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=api_messages,
            temperature=0.7,
            max_tokens=1024
        )

        # Get AI answer
        ai_reply = response.choices[0].message.content

        # Save AI answer
        messages.append({
            "role": "assistant",
            "content": ai_reply
        })

        session["messages"] = messages[-20:]

        return jsonify({"reply": ai_reply})

    except Exception as e:
        print("Error:", e)
        return jsonify({"error": "Something went wrong. Check the terminal."}), 500


# Clear chat
@app.route("/clear", methods=["POST"])
def clear():
    session.pop("messages", None)
    session.pop("pdf_context", None)
    session.pop("pdf_filename", None)
    return jsonify({"message": "Chat cleared"})


@app.route("/upload", methods=["POST"])
def upload_pdf():
    uploaded_file = request.files.get("pdf")

    if not uploaded_file or uploaded_file.filename == "":
        return jsonify({"error": "Please select a PDF file"}), 400

    if not uploaded_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    filename = secure_filename(uploaded_file.filename)
    if not filename:
        return jsonify({"error": "Invalid PDF filename"}), 400

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    try:
        uploaded_file.save(file_path)
        reader = PdfReader(file_path)
        text_parts = []

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        pdf_text = "\n\n".join(text_parts).strip()

        if not pdf_text:
            os.remove(file_path)
            return jsonify({"error": "The PDF contains no readable text"}), 400

        session["pdf_context"] = pdf_text[:50000]
        session["pdf_filename"] = filename

        return jsonify({
            "message": f"{filename} uploaded successfully",
            "filename": filename
        })

    except Exception as error:
        if os.path.exists(file_path):
            os.remove(file_path)
        print("PDF upload error:", error)
        return jsonify({"error": "Unable to read the PDF"}), 400


# Run application
if __name__ == "__main__":
    app.run(debug=True)
