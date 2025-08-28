import streamlit as st
from qa import load_qa_model, answer_question, AVAILABLE_MODELS
import html

st.set_page_config(page_title='QA with Transformers', page_icon='🤖', layout='wide')

# --- Custom CSS for unique, clean styling ---
st.markdown("""
<style>
:root { --radius: 20px; }
.block-container { padding-top: 2rem; }
div[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
  color: #fff;
}
.sidebar-title {
  color: #fff; font-size: 1.3rem; font-weight: 700; margin-top: 0.5rem;
}
.sidebar-note { color: #9ca3af; font-size: 0.9rem; }
.model-card {
  background: #111827; border: 1px solid #1f2937; padding: 0.75rem 1rem;
  border-radius: var(--radius); color: #e5e7eb; margin-bottom: 0.5rem;
}
.answer-badge {
  display: inline-block; padding: 0.35rem 0.6rem; border-radius: 9999px;
  background: #111827; border: 1px solid #1f2937; color: #e5e7eb; font-size: 0.85rem;
}
.context-card, .question-card, .result-card {
  background: #ffffff; border: 1px solid #e5e7eb; padding: 1rem;
  border-radius: var(--radius);
  box-shadow: 0 8px 30px rgba(0,0,0,0.05);
}
.highlight {
  background: linear-gradient(90deg, #fef08a 0%, #fde68a 100%);
  border-radius: 0.5rem; padding: 0.1rem 0.25rem;
}
.footer {
  color: #6b7280; font-size: 0.85rem; padding-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.markdown('<div class="sidebar-title">⚙️ Settings</div>', unsafe_allow_html=True)
model_label = st.sidebar.selectbox(
    "Choose a model",
    list(AVAILABLE_MODELS.keys()),
    index=0
)
model_name = AVAILABLE_MODELS[model_label]
max_len = st.sidebar.slider("Max Answer Length (tokens)", 8, 128, 64, 1)
st.sidebar.markdown('<div class="sidebar-note">Tip: DistilBERT is fast. Try BERT-Large for (usually) higher accuracy.</div>', unsafe_allow_html=True)

# --- Cache the model ---
@st.cache_resource(show_spinner=True)
def get_model_and_tokenizer(name):
    return load_qa_model(name)

with st.spinner(f"Loading model: {model_label}"):
    tokenizer, model = get_model_and_tokenizer(model_name)

st.title("🤖 Question Answering with Transformers")
st.caption("Ask any question about your passage. Extractive QA (span prediction).")

col1, col2 = st.columns([1,1])
with col1:
    context = st.text_area("📜 Context / Passage", height=250, placeholder="Paste the passage here...",
                           help="Provide the paragraph or article to answer from.")

with col2:
    question = st.text_area("❓ Question", height=100, placeholder="Type your question...")
    run = st.button("🔍 Get Answer", use_container_width=True)

if run and context.strip() and question.strip():
    result = answer_question(tokenizer, model, context, question, max_answer_len=max_len)
    answer = result['answer']
    conf = result['confidence']
    cstart, cend = result['char_start'], result['char_end']

    st.markdown("### ✅ Answer")
    st.markdown(f'<span class="answer-badge">Confidence: {conf:.3f}</span>', unsafe_allow_html=True)
    st.write("")
    st.markdown(f"**{html.escape(answer)}**")

    st.markdown("### 🔦 Highlight in Context")
    if cstart is not None and cend is not None and 0 <= cstart <= len(context) and 0 <= cend <= len(context):
        before = html.escape(context[:cstart])
        mid = html.escape(context[cstart:cend])
        after = html.escape(context[cend:])
        st.markdown(f'<div class="context-card">{before}<span class="highlight">{mid}</span>{after}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="context-card">{html.escape(context)}</div>', unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="result-card">
      <b>How it works</b><br/>
      1) Paste your context on the left.<br/>
      2) Type your question.<br/>
      3) Click <i>Get Answer</i> to extract the best span from the passage.
      <div class="footer">Powered by 🤗 Transformers. Works best with factual passages.</div>
    </div>
    """, unsafe_allow_html=True)

# --- Evaluation inside the app (optional) ---
st.markdown("---")
st.subheader("📊 Quick Evaluation (SQuAD v1.1-style JSON)")
uploaded = st.file_uploader("Upload a small SQuAD-style JSON (v1.1 structure). We'll compute EM/F1.", type=["json"])
if uploaded is not None:
    import json
    from qa import metric_max_over_ground_truths, exact_match_score, f1_score
    data = json.load(uploaded)
    examples = 0
    em_total = 0.0
    f1_total = 0.0
    for article in data.get('data', []):
        for para in article.get('paragraphs', []):
            ctx = para['context']
            for qa_ in para['qas']:
                q = qa_['question']
                answers = [a['text'] for a in qa_['answers']]
                res = answer_question(tokenizer, model, ctx, q, max_answer_len=max_len)
                pred = res['answer']
                em = metric_max_over_ground_truths(exact_match_score, pred, answers)
                f1 = metric_max_over_ground_truths(f1_score, pred, answers)
                em_total += float(em); f1_total += float(f1); examples += 1
    if examples:
        st.success(f"Examples: {examples} | EM: {100.0*em_total/examples:.2f} | F1: {100.0*f1_total/examples:.2f}")
    else:
        st.warning("No QAs found in the uploaded file.")
