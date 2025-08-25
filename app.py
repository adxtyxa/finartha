import streamlit as st
from huggingface_hub import InferenceClient
import tomllib
import plotly.express as px
import pandas as pd

from system_prompts import SYSTEM_PROMPTS

# -------------------------------
# Initialize Session State Values
# -------------------------------
if "language" not in st.session_state:
    st.session_state.language = "English"  # Default language

if "model" not in st.session_state:
    st.session_state.model = "mistralai/Mistral-7B-Instruct-v0.3"  # Default model

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_started" not in st.session_state:
    st.session_state.chat_started = False

# -----------------------------
# Load Hugging Face API Token
# -----------------------------
with open(".streamlit/secrets.toml", "rb") as f:
    secrets = tomllib.load(f)

HF_TOKEN = secrets["HF_API_TOKEN"]

# -----------------------------
# Hugging Face Models & Langs
# -----------------------------
AVAILABLE_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.3",  # default
    "meta-llama/Meta-Llama-3-8B-Instruct",
]

LANGUAGES = ["Telugu", "Hindi", "English"]

# -----------------------------
# Translation Helper
# -----------------------------
translate_client = InferenceClient(token=HF_TOKEN)

def translate_text(text, target_lang):
    """Translate English → target language if needed."""
    try:
        if target_lang == "English":
            return text
        elif target_lang == "Hindi":
            model = "Helsinki-NLP/opus-mt-en-hi"
        elif target_lang == "Telugu":
            model = "Helsinki-NLP/opus-mt-en-te"
        else:
            return text

        result = translate_client.text_generation(model=model, prompt=text, max_new_tokens=256)
        return result.strip()
    except Exception:
        return text  # fallback

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Finartha – Finance Assistant", layout="wide")
st.markdown(
    """
    <style>
    body { background-color: #f7f9fc; }
    .stApp { background: linear-gradient(135deg, #d4eaf7, #f9f9f9); }
    h1 { color: #2a4d69 !important; }
    .stSidebar { background-color: #eef2f7; }
    div[data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💠 Finartha – Your Personal Finance Assistant")

# Sidebar options
st.sidebar.header("⚙️ Settings")
model_choice = st.sidebar.selectbox("Select Model", AVAILABLE_MODELS, index=0)
language_choice = st.sidebar.radio("Select Language", LANGUAGES, index=2)

# Initialize HF client
client = InferenceClient(model=model_choice, token=HF_TOKEN)

# System prompt based on language
system_prompt = SYSTEM_PROMPTS[language_choice]

# -----------------------------
# Suggested Questions Section
# -----------------------------
suggested_questions = {
    "English": [
        "How much should I save monthly based on my income?",
        "Can you create a simple budget for me?",
        "What percentage of income should go to investments?",
        "How do I track unnecessary expenses?",
    ],
    "Hindi": [
        "मेरी आय के आधार पर मुझे हर महीने कितना बचाना चाहिए?",
        "क्या आप मेरे लिए एक सरल बजट बना सकते हैं?",
        "आय का कितने प्रतिशत निवेश में जाना चाहिए?",
        "मैं अनावश्यक खर्चों को कैसे ट्रैक करूं?",
    ],
    "Telugu": [
        "నా ఆదాయానికి అనుగుణంగా నేను ప్రతి నెల ఎంత పొదుపు చేయాలి?",
        "మీరు నాకు ఒక సరళమైన బడ్జెట్ తయారు చేస్తారా?",
        "ఆదాయం లో ఎంత శాతం పెట్టుబడులకు వెళ్ళాలి?",
        "అవసరం లేని ఖర్చులను నేను ఎలా ట్రాక్ చేయాలి?",
    ],
}

if st.session_state.get("show_suggestions", True):
    st.markdown("### 💡 Suggested Questions to Get Started")
    q_list = suggested_questions[language_choice]

    cols = st.columns(len(q_list))
    for i, q in enumerate(q_list):
        if cols[i].button(q):
            st.session_state.messages.append({"role": "user", "content": q})
            messages = [
                {"role": "system", "content": system_prompt},
                *st.session_state.messages
            ]
            try:
                response = client.chat.completions.create(
                    model=st.session_state.model,
                    messages=messages,
                    max_tokens=512,
                )
                bot_reply = response.choices[0].message["content"]
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})
                st.session_state.show_suggestions = False
                st.rerun()
            except Exception as e:
                st.error(f"⚠️ Error: {str(e)}")

# -----------------------------
# Chat History
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": system_prompt}
    ]

# Display chat
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# -----------------------------
# User Input Box
# -----------------------------
if user_input := st.chat_input("Ask me about your finances..."):
    st.session_state.chat_started = True

    # Translate user input if language != English
    translated_input = translate_text(user_input, st.session_state.language)

    st.session_state.messages.append({"role": "user", "content": translated_input})

    with st.chat_message("user"):
        if st.session_state.language == "English":
            st.markdown(user_input)
        else:
            st.markdown(f"📝 {user_input}\n\n🔄 Sent as: {translated_input}")

    # Query HF API
    try:
        response = client.chat.completions.create(
            model=model_choice,
            messages=[
                {"role": "system", "content": system_prompt},
                *st.session_state.messages,
            ],
            max_tokens=500
        )
        bot_reply = response.choices[0].message["content"]
    except Exception as e:
        bot_reply = f"❌ Error: {e}"

    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

    with st.chat_message("assistant"):
        st.markdown(bot_reply)

        # Finance visualization
        if "spending" in user_input.lower() or "budget" in user_input.lower():
            data = {
                "Category": ["Rent", "Food", "Transport", "Savings", "Entertainment"],
                "Amount": [15000, 8000, 3000, 5000, 2000]
            }
            df = pd.DataFrame(data)

            st.subheader("📊 Sample Budget Breakdown")
            st.dataframe(df)

            fig = px.pie(df, values="Amount", names="Category", title="Budget Distribution")
            st.plotly_chart(fig, use_container_width=True)
