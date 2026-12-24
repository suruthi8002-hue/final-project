import os
import hashlib
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PDF LEARN AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    st.error(
        "Groq API key not found. "
        "Please add GROQ_API_KEY to your .env file."
    )
    st.stop()

try:
    client = Groq(api_key=API_KEY)
except Exception as error:
    st.error(f"Groq initialization failed: {error}")
    st.stop()

MODEL = "openai/gpt-oss-20b"


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
    color: #172033;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #172554;
}

.subtitle {
    font-size: 16px;
    color: #64748B;
    margin-bottom: 25px;
}

.feature-card {
    background: white;
    padding: 23px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    min-height: 160px;
    margin-bottom: 15px;
}

.feature-card h3 {
    color: #1D4ED8;
    font-size: 19px;
}

.feature-card p {
    color: #64748B;
    font-size: 14px;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stChatMessage"] {
    background-color: white;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SESSION STATE
# =====================================================

defaults = {
    "messages": [],
    "chunks": [],
    "pdf_text": "",
    "pdf_name": "",
    "pdf_hash": "",
    "page_count": 0,
    "summary": "",
    "quiz": "",
    "last_explanation": ""
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 5. PDF PROCESSING
# =====================================================

def extract_pdf(file_bytes):

    import io

    reader = PdfReader(io.BytesIO(file_bytes))

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    return pages


# =====================================================
# 6. TEXT CHUNKING
# =====================================================

def create_chunks(pages):

    chunks = []

    chunk_size = 180
    overlap = 40

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            text = " ".join(words[start:end])

            chunks.append({
                "page": page["page"],
                "text": text
            })

            start += chunk_size - overlap

    return chunks


# =====================================================
# 7. FIND RELEVANT PDF CONTENT
# =====================================================

def retrieve_context(question, chunks, top_k=5):

    stop_words = {
        "what", "is", "are", "the", "a", "an",
        "of", "in", "to", "for", "and", "or",
        "explain", "tell", "me", "about", "how",
        "why", "can", "you", "please", "with",
        "from", "this", "that", "it", "give"
    }

    question_words = {
        word.lower().strip(".,?!:;()[]{}")
        for word in question.split()
    }

    question_words -= stop_words

    scored_chunks = []

    for chunk in chunks:

        chunk_words = {
            word.lower().strip(".,?!:;()[]{}")
            for word in chunk["text"].split()
        }

        score = len(
            question_words.intersection(chunk_words)
        )

        if score > 0:

            scored_chunks.append(
                (score, chunk)
            )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected = [
        item[1]
        for item in scored_chunks[:top_k]
    ]

    if not selected:
        return ""

    context = ""

    for chunk in selected:

        context += (
            f"\nPDF Page {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    return context


# =====================================================
# 8. GROQ AI FUNCTION
# =====================================================

def generate_ai_response(system_prompt, user_prompt):

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        max_completion_tokens=2000

    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("AI returned an empty response.")

    return answer


# =====================================================
# 9. PDF CHAT FUNCTION
# =====================================================

def ask_pdf(question):

    context = retrieve_context(
        question,
        st.session_state.chunks,
        top_k=5
    )

    if not context:

        return (
            "I couldn't find a sufficiently relevant section "
            "in the uploaded PDF for this question. "
            "Try using keywords from your document."
        )

    system_prompt = """
    You are PDF LEARN AI, an intelligent academic
    learning assistant.

    Your job is to help students understand their
    uploaded PDF documents.

    INSTRUCTIONS:

    1. Answer using the supplied PDF context.
    2. Use simple and clear English.
    3. Explain difficult concepts step by step.
    4. Use headings and bullet points where useful.
    5. Give examples when appropriate.
    6. Do not invent PDF information.
    7. If the answer is not available in the
       supplied context, clearly say so.
    8. Mention PDF page numbers when possible.
    9. Be friendly and educational.
    """

    prompt = f"""
    STUDENT QUESTION:

    {question}

    RELEVANT PDF CONTENT:

    {context}

    Answer the student's question based on
    the supplied PDF content.
    """

    return generate_ai_response(
        system_prompt,
        prompt
    )


# =====================================================
# 10. PDF SUMMARY FUNCTION
# =====================================================

def generate_summary():

    # Limit the input to avoid oversized requests.
    content = st.session_state.pdf_text[:18000]

    system_prompt = """
    You are an expert academic PDF summarizer.

    Create clear, structured and student-friendly
    summaries using simple English.
    """

    prompt = f"""
    Summarize the following PDF content.

    Include:

    1. Document Overview
    2. Main Topics
    3. Important Concepts
    4. Key Definitions
    5. Important Points
    6. Simple Examples
    7. Conclusion

    PDF CONTENT:

    {content}
    """

    return generate_ai_response(
        system_prompt,
        prompt
    )


# =====================================================
# 11. TOPIC EXPLANATION FUNCTION
# =====================================================

def explain_topic(topic, level):

    context = retrieve_context(
        topic,
        st.session_state.chunks,
        top_k=6
    )

    if not context:
        return (
            "I couldn't find this topic in the uploaded PDF. "
            "Try entering a topic or keyword that appears "
            "in your document."
        )

    system_prompt = """
    You are an experienced college professor
    and an intelligent AI learning assistant.

    Explain academic concepts in simple language.
    """

    prompt = f"""
    TOPIC: {topic}

    EXPLANATION LEVEL: {level}

    PDF CONTENT:

    {context}

    Explain the topic with:

    1. Simple definition
    2. Detailed explanation
    3. How it works
    4. Important points
    5. Real-world example
    6. Short conclusion

    Use the PDF as your primary source.
    Mention relevant page numbers.
    """

    return generate_ai_response(
        system_prompt,
        prompt
    )


# =====================================================
# 12. QUIZ GENERATION FUNCTION
# =====================================================

def generate_quiz(number):

    content = st.session_state.pdf_text[:16000]

    system_prompt = """
    You are an expert educational quiz generator.

    Generate accurate multiple-choice questions
    based on the provided study material.
    """

    prompt = f"""
    Generate exactly {number} MCQ questions
    from the following PDF content.

    For every question provide:

    Question:
    A)
    B)
    C)
    D)

    Correct Answer:
    Explanation:

    Requirements:

    - Four options per question.
    - Only one correct answer.
    - Questions should cover different topics.
    - Use clear and simple English.
    - Do not create questions outside the PDF.

    PDF CONTENT:

    {content}
    """

    return generate_ai_response(
        system_prompt,
        prompt
    )


# =====================================================
# 13. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 📚 PDF LEARN AI")

    st.caption("YOUR PERSONAL AI STUDY ASSISTANT")

    st.markdown("---")

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Select a feature",

        [
            "🏠 Dashboard",
            "💬 AI PDF Chat",
            "📝 PDF Summary",
            "🧠 Topic Explainer",
            "🎯 Quiz Generator"
        ],

        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose your study document",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        current_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if current_hash != st.session_state.pdf_hash:

            try:

                with st.spinner("Processing PDF..."):

                    pages = extract_pdf(file_bytes)

                    if not pages:

                        st.error(
                            "No readable text found. "
                            "This PDF may contain scanned images."
                        )

                    else:

                        chunks = create_chunks(pages)

                        st.session_state.chunks = chunks

                        st.session_state.pdf_text = "\n\n".join(
                            page["text"]
                            for page in pages
                        )

                        st.session_state.pdf_name = uploaded_file.name

                        st.session_state.pdf_hash = current_hash

                        st.session_state.page_count = len(pages)

                        st.session_state.messages = []

                        st.session_state.summary = ""

                        st.session_state.quiz = ""

                        st.session_state.last_explanation = ""

                        st.success("PDF uploaded successfully!")

            except Exception as error:

                st.error(f"PDF processing error: {error}")

    if st.session_state.pdf_name:

        st.markdown("---")

        st.markdown("### Current Document")

        st.write("📄", st.session_state.pdf_name)

        st.caption(
            f"Readable pages: {st.session_state.page_count}"
        )

        if st.button(
            "🗑️ Remove PDF",
            use_container_width=True
        ):

            st.session_state.chunks = []
            st.session_state.pdf_text = ""
            st.session_state.pdf_name = ""
            st.session_state.pdf_hash = ""
            st.session_state.page_count = 0
            st.session_state.messages = []
            st.session_state.summary = ""
            st.session_state.quiz = ""
            st.session_state.last_explanation = ""

            st.rerun()

    st.markdown("---")

    st.caption("Powered by Python + Streamlit + Groq AI")


# =====================================================
# 14. DASHBOARD
# =====================================================

if selected_page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">PDF LEARN AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Your Intelligent AI-Powered PDF Learning Assistant. '
        'Read, Learn, Understand and Test Your Knowledge.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.pdf_name:

        st.success(
            f"📄 Active document: {st.session_state.pdf_name}"
        )

    else:

        st.info(
            "Upload a PDF from the sidebar to begin learning."
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <h3>📄 PDF Reader</h3>
            <p>Upload your academic PDF and
            extract readable document content.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <h3>💬 AI PDF Chat</h3>
            <p>Ask questions and understand
            your PDF using an intelligent chatbot.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">
            <h3>📝 Smart Summary</h3>
            <p>Generate structured summaries
            of your academic documents.</p>
        </div>
        """, unsafe_allow_html=True)

    col4, col5, col6 = st.columns(3)

    with col4:

        st.markdown("""
        <div class="feature-card">
            <h3>🧠 Topic Explainer</h3>
            <p>Understand complex concepts
            with beginner-friendly explanations.</p>
        </div>
        """, unsafe_allow_html=True)

    with col5:

        st.markdown("""
        <div class="feature-card">
            <h3>🎯 AI Quiz Generator</h3>
            <p>Create multiple-choice questions
            from your uploaded PDF.</p>
        </div>
        """, unsafe_allow_html=True)

    with col6:

        st.markdown("""
        <div class="feature-card">
            <h3>🎓 Smart Learning</h3>
            <p>Improve your understanding
            through interactive AI learning.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### How to use")

    st.write("1. Upload your PDF document.")
    st.write("2. Open AI PDF Chat.")
    st.write("3. Ask questions about your document.")
    st.write("4. Generate a summary or explain a topic.")
    st.write("5. Test your knowledge with AI quizzes.")


# =====================================================
# 15. AI PDF CHAT
# =====================================================

elif selected_page == "💬 AI PDF Chat":

    st.title("💬 Chat with Your PDF")

    st.caption(
        "Ask questions about your uploaded study material."
    )

    if not st.session_state.chunks:

        st.warning("Please upload a PDF first.")

    else:

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything about your PDF..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("AI is preparing your answer..."):

                    try:

                        answer = ask_pdf(question)

                        st.markdown(answer)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as error:

                        st.error(
                            f"Groq API error: {error}"
                        )

        if st.button("Clear Conversation"):

            st.session_state.messages = []

            st.rerun()


# =====================================================
# 16. PDF SUMMARY
# =====================================================

elif selected_page == "📝 PDF Summary":

    st.title("📝 AI PDF Summarizer")

    st.caption(
        "Convert your study document into simple notes."
    )

    if not st.session_state.pdf_text:

        st.warning("Please upload a PDF first.")

    else:

        st.info(
            f"Document: {st.session_state.pdf_name}"
        )

        if st.button(
            "✨ Generate Summary",
            use_container_width=True
        ):

            try:

                with st.spinner("Generating your summary..."):

                    st.session_state.summary = generate_summary()

            except Exception as error:

                st.error(f"Summary error: {error}")

        if st.session_state.summary:

            st.markdown("---")

            st.markdown("### 📖 Your PDF Summary")

            st.markdown(st.session_state.summary)

            st.download_button(
                "⬇️ Download Summary",
                data=st.session_state.summary,
                file_name="PDF_Learning_Summary.txt",
                mime="text/plain"
            )


# =====================================================
# 17. TOPIC EXPLAINER
# =====================================================

elif selected_page == "🧠 Topic Explainer":

    st.title("🧠 AI Topic Explainer")

    st.caption(
        "Learn difficult topics through simple explanations."
    )

    if not st.session_state.chunks:

        st.warning("Please upload a PDF first.")

    else:

        topic = st.text_input(
            "Enter your topic",
            placeholder="Example: Artificial Intelligence"
        )

        level = st.selectbox(
            "Choose your learning level",

            [
                "Beginner",
                "Intermediate",
                "Detailed Academic Explanation"
            ]
        )

        if st.button(
            "Explain Topic",
            use_container_width=True
        ):

            if topic.strip():

                try:

                    with st.spinner("Preparing explanation..."):

                        explanation = explain_topic(
                            topic,
                            level
                        )

                        st.session_state.last_explanation = explanation

                except Exception as error:

                    st.error(
                        f"Topic explanation error: {error}"
                    )

            else:

                st.warning("Please enter a topic.")

        if st.session_state.last_explanation:

            st.markdown("---")

            st.markdown("### 📚 Explanation")

            st.markdown(
                st.session_state.last_explanation
            )


# =====================================================
# 18. QUIZ GENERATOR
# =====================================================

elif selected_page == "🎯 Quiz Generator":

    st.title("🎯 AI Quiz Generator")

    st.caption(
        "Generate MCQ questions from your uploaded study PDF."
    )

    if not st.session_state.pdf_text:

        st.warning("Please upload a PDF first.")

    else:

        number = st.selectbox(
            "Select number of questions",
            [5, 10, 15]
        )

        if st.button(
            "Generate AI Quiz",
            use_container_width=True
        ):

            try:

                with st.spinner("Creating your quiz..."):

                    st.session_state.quiz = generate_quiz(
                        number
                    )

            except Exception as error:

                st.error(
                    f"Quiz generation error: {error}"
                )

        if st.session_state.quiz:

            st.markdown("---")

            st.markdown("### 📝 Your AI Quiz")

            st.markdown(st.session_state.quiz)

            st.download_button(
                "⬇️ Download Quiz",
                data=st.session_state.quiz,
                file_name="PDF_AI_Quiz.txt",
                mime="text/plain"
            )


# =====================================================
# 19. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#64748B;">
        <h4>📚 PDF LEARN AI</h4>
        Intelligent Learning Assistant |
        Powered by Groq AI
    </div>
    """,
    unsafe_allow_html=True
)