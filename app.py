import os
import math
import re
import html
import json
import urllib.request
import urllib.error
from collections import Counter
import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# ==========================================================
# GROQ API KEY
# ==========================================================
API_KEY = ""

# Weighted 100-Point Legal Risk Rubric: (Category Name, Max Points, RAG Search Query)
RISK_RUBRIC = [
    ("Forced Arbitration & Class-Action Waiver", 20, "binding arbitration waive right to sue class action lawsuit jury trial dispute"),
    ("Auto-Renewal & No-Refund Policy", 15, "automatic renewal subscription charge non-refundable no refunds cancel billing"),
    ("Liability Cap & Warranty Disclaimers", 15, "limitation of liability as is without warranty damages indemnification"),
    ("Unilateral Changes & Termination", 15, "modify change terms without notice suspend terminate delete account"),
    ("Data Collection & Third-Party Sharing", 15, "personal data share third party advertisers tracking cookies profiling sell"),
    ("User Content & IP License", 10, "perpetual royalty-free irrevocable license user content feedback"),
    ("Pricing & Fee Changes", 10, "price change fees charges billing payment increase"),
]

SAMPLE_POLICY = """
[Section 1: Information Collection and Third-Party Sharing]
We collect your contact details, IP address, and browsing habits. We may share anonymized demographic data with third-party advertising partners to deliver tailored advertisements. We do not sell your personally identifiable information (such as your full name or email address) to third parties for monetary compensation without your explicit consent.

[Section 2: Geolocation and Device Tracking]
When enabled in your device settings, our application accesses precise GPS location data and Wi-Fi network information to provide location-based recommendations. You may revoke location permissions at any time through your operating system settings, though certain map-related features will cease functioning.

[Section 3: User-Generated Content and Intellectual Property]
By uploading images, comments, or other content to our platform, you grant us a worldwide, royalty-free, perpetual, and non-exclusive license to use, host, reproduce, and display that content in connection with providing and promoting our services. You retain ownership of all intellectual property rights in your content.

[Section 4: Cancellation, Refunds, and Inactivity]
Subscriptions renew automatically each month unless canceled at least 24 hours prior to the billing cycle end date. Payments are non-refundable, except where required by local consumer protection statutes. If an account remains inactive for 12 consecutive months, we reserve the right to delete the account and its associated stored data.

[Section 5: Arbitration and Dispute Resolution]
Any controversy or dispute arising out of or relating to these terms shall be settled by binding individual arbitration rather than in court. You agree to waive any right to participate in a class-action lawsuit or class-wide arbitration proceeding against the company.
"""

# --- Helper to Load Key Automatically ---
def get_api_key():
    if API_KEY and API_KEY != "PASTE_YOUR_GROQ_API_KEY_HERE":
        return API_KEY
    if os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY")
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""

# --- Direct Groq REST Client (Zero External Package Needed) ---
def groq_request(api_key, endpoint, payload=None):
    url = f"https://api.groq.com/openai/v1/{endpoint}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "PolicyGuard/1.0"
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq API error ({e.code}): {err_body}")

def get_active_model(api_key):
    if "active_model" in st.session_state and st.session_state.active_model:
        return st.session_state.active_model
    models_data = groq_request(api_key, "models")
    all_models = [m["id"] for m in models_data.get("data", [])]
    standard_models = [
        m for m in all_models
        if any(brand in m.lower() for brand in ["llama", "gemma", "mixtral", "deepseek", "qwen"])
        and "guard" not in m.lower()
        and "vision" not in m.lower()
    ]
    chosen = standard_models[0] if standard_models else all_models[0]
    st.session_state.active_model = chosen
    return chosen

def call_groq_chat(api_key, messages, temperature=0.2):
    model_id = get_active_model(api_key)
    resp = groq_request(api_key, "chat/completions", {
        "model": model_id,
        "messages": messages,
        "temperature": temperature
    })
    return resp["choices"][0]["message"]["content"]

# --- Core Multilingual RAG Functions ---
def split_into_sections(raw_text):
    raw_sections = raw_text.strip().split("\n\n")
    if len(raw_sections) <= 2 and len(raw_text) > 800:
        raw_sections = [line for line in raw_text.strip().split("\n") if len(line.strip()) > 30]

    sections = []
    for i, sec in enumerate(raw_sections):
        cleaned = sec.strip()
        if cleaned:
            header_match = re.search(r"\[(.*?)\]", cleaned)
            if header_match:
                header = header_match.group(1)
            else:
                first_line = cleaned.split("\n")[0].strip()
                header = first_line[:60] if first_line else f"Section {i+1}"
            sections.append({"header": header, "text": cleaned})
    return sections

def tokenize(text):
    words = re.findall(r"\w+", text.lower())
    if len(words) < 5 and len(text.strip()) > 15:
        cleaned = re.sub(r"\s+", "", text.lower())
        return [cleaned[i:i+3] for i in range(max(1, len(cleaned) - 2))]
    return words

def score_similarity(query_words, section_words):
    q_vec = Counter(query_words)
    s_vec = Counter(section_words)
    intersection = set(q_vec.keys()) & set(s_vec.keys())
    numerator = sum(q_vec[word] * s_vec[word] for word in intersection)

    q_norm = math.sqrt(sum(count ** 2 for count in q_vec.values()))
    s_norm = math.sqrt(sum(count ** 2 for count in s_vec.values()))

    if q_norm == 0 or s_norm == 0:
        return 0.0
    return numerator / (q_norm * s_norm)

def find_relevant_clauses(query, sections, top_k=1):
    q_tokens = tokenize(query)
    scored = []
    for section in sections:
        s_tokens = tokenize(section["text"])
        score = score_similarity(q_tokens, s_tokens)
        scored.append((score, section))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]

def is_valid_language(api_key, lang_name):
    """Validates whether the user-entered language is a real human language."""
    cleaned = lang_name.strip()
    if not cleaned or len(cleaned) < 2 or not re.fullmatch(r"[A-Za-z\s\-]+", cleaned):
        return False
    cache_key = cleaned.lower()
    if cache_key in st.session_state.valid_lang_cache:
        return st.session_state.valid_lang_cache[cache_key]
    try:
        ans = call_groq_chat(api_key, [
            {"role": "system", "content": "Is the user input a real, recognized human language (not fictional, not gibberish)? Reply ONLY with YES or NO."},
            {"role": "user", "content": cleaned}
        ], temperature=0.0)
        valid = ans.strip().upper().startswith("YES")
    except Exception:
        valid = False
    st.session_state.valid_lang_cache[cache_key] = valid
    return valid

def detect_language(api_key, sample_text):
    try:
        lang = call_groq_chat(api_key, [
            {"role": "system", "content": "Identify the primary language of the text. Reply with ONLY the language name in English (e.g., English, Spanish, Hindi, French, Japanese)."},
            {"role": "user", "content": sample_text[:500]}
        ], temperature=0.0)
        return lang.strip().split()[0].strip(".,:")
    except Exception:
        return "English"

def translate_query(api_key, query_text, target_language):
    if target_language.lower() == "english":
        return query_text
    try:
        return call_groq_chat(api_key, [
            {"role": "system", "content": f"Translate the following search keywords or question into {target_language}. Return ONLY the translation, nothing else."},
            {"role": "user", "content": query_text}
        ], temperature=0.0).strip()
    except Exception:
        return query_text

def scan_for_red_flags(api_key, sections, doc_language="English", output_language="English"):
    rubric_queries = [q for _, _, q in RISK_RUBRIC]
    if doc_language.lower() != "english":
        joined_q = "\n".join([f"{i+1}. {q}" for i, q in enumerate(rubric_queries)])
        trans_text = call_groq_chat(api_key, [
            {"role": "system", "content": f"Translate each numbered line of legal search keywords into {doc_language}. Keep the exact numbering (1. ... 7.)."},
            {"role": "user", "content": joined_q}
        ], temperature=0.0)
        translated_lines = re.findall(r"\d+\.\s*(.+)", trans_text)
        if len(translated_lines) == len(RISK_RUBRIC):
            rubric_queries = translated_lines

    flagged_clauses = {}
    for query in rubric_queries:
        matches = find_relevant_clauses(query, sections, top_k=2)
        for score, clause in matches:
            if score > 0.03 and clause["header"] not in flagged_clauses:
                flagged_clauses[clause["header"]] = clause["text"]

    if not flagged_clauses:
        for sec in sections[:6]:
            flagged_clauses[sec["header"]] = sec["text"]

    combined_clauses = "\n\n".join(flagged_clauses.values())[:14000]
    category_list = "\n".join([f"- {name}" for name, _, _ in RISK_RUBRIC])

    system_instruction = (
        f"You are a strict consumer protection auditor. The provided Terms of Service clauses may be in ANY language. "
        f"Evaluate them against each of the 7 risk categories below.\n\n"
        f"IMPORTANT LANGUAGE RULE:\n"
        f"Write the SUMMARY sentence and every reason/explanation in **{output_language}**. "
        f"Keep ONLY the structural labels (`SUMMARY:`, `RATINGS:`, the numbered English category names, and `NONE`/`MODERATE`/`SEVERE`) exact so the system can parse them.\n\n"
        "For EACH category, assign a severity:\n"
        "- SEVERE: The clause clearly restricts user rights (e.g., mandatory arbitration, class-action waiver, no refunds, broad perpetual content license, full liability disclaimer, unilateral changes).\n"
        "- MODERATE: The clause has partial restrictions, vague wording, or conditional consumer protections.\n"
        "- NONE: Not present or completely consumer-friendly.\n\n"
        "Respond using EXACTLY this format:\n"
        f"SUMMARY: <One concise sentence in {output_language} summarizing the overall consumer risk>\n"
        "RATINGS:\n"
        f"1. Forced Arbitration & Class-Action Waiver | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"2. Auto-Renewal & No-Refund Policy | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"3. Liability Cap & Warranty Disclaimers | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"4. Unilateral Changes & Termination | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"5. Data Collection & Third-Party Sharing | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"6. User Content & IP License | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n"
        f"7. Pricing & Fee Changes | <NONE or MODERATE or SEVERE> | <1-sentence reason in {output_language} + short quote>\n\n"
        "Base your evaluation STRICTLY on the provided clauses."
    )

    raw_output = call_groq_chat(api_key, [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": f"Categories:\n{category_list}\n\nExtracted Clauses:\n{combined_clauses}"}
    ], temperature=0.1)

    summary_match = re.search(r"SUMMARY:\s*(.+)", raw_output)
    summary = summary_match.group(1).strip() if summary_match else "Review the flagged clauses on the left."

    total_score = 0
    findings_lines = []
    for name, max_pts, _ in RISK_RUBRIC:
        pattern = re.compile(rf"{re.escape(name)}\s*\|\s*(NONE|MODERATE|SEVERE)\s*\|\s*(.+)", re.IGNORECASE)
        match = pattern.search(raw_output)
        if match:
            level = match.group(1).upper()
            reason = match.group(2).strip()
            if level == "SEVERE":
                pts = max_pts
            elif level == "MODERATE":
                pts = round(max_pts * 0.6)
            else:
                pts = 0
            total_score += pts
            if pts > 0:
                findings_lines.append(f"- **[{level} | +{pts} pts] {name}:** {reason}")
        else:
            findings_lines.append(f"- **[Checked] {name}:** No clear trigger parsed.")

    risk_score = min(100, total_score)
    if risk_score < 25:
        verdict = "Safe"
    elif risk_score < 50:
        verdict = "Caution"
    elif risk_score < 75:
        verdict = "High Risk"
    else:
        verdict = "Severe Risk / Potential Scam"

    flags_md = "\n".join(findings_lines) if findings_lines else raw_output
    return risk_score, verdict, summary, flags_md, set(flagged_clauses.keys())

def generate_explanation(api_key, user_question, context_clause, output_language="English"):
    system_instruction = (
        f"You are an expert consumer rights advocate. The provided policy clause may be in any language. "
        f"Write your ENTIRE response in **{output_language}**.\n\n"
        "Guidelines:\n"
        "1. Base your answer STRICTLY on the provided policy clause.\n"
        f"2. Start with a direct 1-sentence answer in {output_language}.\n"
        f"3. Provide a 2-3 sentence plain-language explanation in {output_language}.\n"
        f"4. Quote the exact sentence from the policy supporting your answer (and translate it into {output_language} if the policy is in a different language).\n"
        f"5. Assign a Consumer Risk Level (Low / Medium / High) with a brief justification in {output_language}."
    )
    user_prompt = f"Relevant Policy Clause:\n{context_clause['text']}\n\nUser Question:\n{user_question}"
    return call_groq_chat(api_key, [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt}
    ], temperature=0.2)

def extract_pdf_text(uploaded_file):
    if not PdfReader:
        return "Error: 'pypdf' is not installed. Run 'python -m pip install pypdf'."
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)

def render_risk_bar(score, verdict, summary):
    if score < 25:
        color = "#16A34A"
    elif score < 50:
        color = "#D97706"
    else:
        color = "#DC2626"
    safe_verdict = html.escape(verdict)
    safe_summary = html.escape(summary)
    return (
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:1rem; margin-bottom:0.75rem;">'
        f'<div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.4rem;">'
        f'<span style="font-size:0.85rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.04em;">Risk Score</span>'
        f'<span style="font-size:1.35rem; font-weight:700; color:#0F172A;">{score}<span style="font-size:0.9rem; color:#64748B;">/100</span> &middot; <span style="color:{color}; font-size:0.95rem;">{safe_verdict}</span></span>'
        f'</div>'
        f'<div style="width:100%; height:8px; background:#E2E8F0; border-radius:4px; overflow:hidden; margin-bottom:0.6rem;">'
        f'<div style="width:{score}%; height:100%; background:{color}; border-radius:4px;"></div>'
        f'</div>'
        f'<div style="font-size:0.86rem; color:#475569; line-height:1.4;">{safe_summary}</div>'
        f'</div>'
    )

# --- Page Config & Clean Legal-Tech Styling ---
st.set_page_config(page_title="PolicyGuard | Legal Redline Inspector", layout="wide")

st.markdown(
    '<style>'
    '#MainMenu {visibility: hidden;}'
    'footer {visibility: hidden;}'
    '.stApp {background-color: #F8FAFC;}'
    '.block-container {padding-top: 3.5rem; padding-bottom: 1.5rem; max-width: 1320px;}'
    '.topbar {background:#1E293B; color:#FFFFFF; padding:0.95rem 1.35rem; border-radius:8px; margin-bottom:1.15rem; display:flex; justify-content:space-between; align-items:center;}'
    '.topbar-title {font-size:1.2rem; font-weight:700; letter-spacing:-0.01em;}'
    '.topbar-sub {font-size:0.84rem; color:#CBD5E1;}'
    '.doc-sec {padding:0.75rem 0.9rem; margin-bottom:0.75rem; border-radius:6px; background:#FFFFFF; border:1px solid #F1F5F9;}'
    '.doc-sec-flagged {padding:0.75rem 0.9rem; margin-bottom:0.75rem; border-radius:6px; background:#FEF2F2; border-left:3px solid #DC2626; border-top:1px solid #FEE2E2; border-right:1px solid #FEE2E2; border-bottom:1px solid #FEE2E2;}'
    '.doc-sec-cited {padding:0.75rem 0.9rem; margin-bottom:0.75rem; border-radius:6px; background:#FFFBEB; border-left:3px solid #D97706; border-top:1px solid #FEF3C7; border-right:1px solid #FEF3C7; border-bottom:1px solid #FEF3C7;}'
    '.doc-header {font-size:0.88rem; font-weight:700; color:#0F172A; margin-bottom:0.3rem; display:flex; justify-content:space-between; align-items:center;}'
    '.doc-body {font-size:0.88rem; color:#334155; line-height:1.55;}'
    '.tag-flagged {font-size:0.72rem; font-weight:600; color:#B91C1C; background:#FEE2E2; padding:0.1rem 0.45rem; border-radius:4px;}'
    '.tag-cited {font-size:0.72rem; font-weight:600; color:#B45309; background:#FEF3C7; padding:0.1rem 0.45rem; border-radius:4px;}'
    '</style>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="topbar">'
    '<span class="topbar-title">PolicyGuard</span>'
    '<span class="topbar-sub">Multilingual Legal Redline &amp; Consumer Risk Inspector</span>'
    '</div>',
    unsafe_allow_html=True
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "audit_data" not in st.session_state:
    st.session_state.audit_data = None
if "active_citation" not in st.session_state:
    st.session_state.active_citation = None
if "doc_lang_cache" not in st.session_state:
    st.session_state.doc_lang_cache = {}
if "valid_lang_cache" not in st.session_state:
    st.session_state.valid_lang_cache = {}

api_key = get_api_key()

# --- Sidebar ---
with st.sidebar:
    st.subheader("Document Input")
    input_method = st.selectbox("Source", ["Use Sample Policy", "Paste Policy Text", "Upload File (.txt / .pdf)"])

    policy_text = ""
    if input_method == "Use Sample Policy":
        policy_text = SAMPLE_POLICY
    elif input_method == "Paste Policy Text":
        policy_text = st.text_area("Paste legal text (any language)", height=220, placeholder="Paste Terms of Service or Privacy Policy in any language...")
    elif input_method == "Upload File (.txt / .pdf)":
        uploaded_file = st.file_uploader("Upload .txt or .pdf", type=["txt", "pdf"])
        if uploaded_file is not None:
            if uploaded_file.name.endswith(".pdf"):
                policy_text = extract_pdf_text(uploaded_file)
            else:
                policy_text = uploaded_file.read().decode("utf-8", errors="ignore")

    st.subheader("Feedback Language")
    lang_choice = st.selectbox(
        "Respond in",
        ["English", "Hindi", "Spanish", "French", "German", "Arabic", "Japanese", "Chinese", "Portuguese", "Other..."]
    )
    valid_language = True
    if lang_choice == "Other...":
        custom_lang = st.text_input("Enter language", placeholder="e.g., Kannada, Tamil, Korean")
        if not custom_lang.strip():
            valid_language = False
            output_language = ""
            st.caption("Please enter a language name.")
        elif not is_valid_language(api_key, custom_lang):
            valid_language = False
            output_language = ""
            st.error("Error: Invalid language")
        else:
            output_language = custom_lang.strip()
    else:
        output_language = lang_choice

    sections = split_into_sections(policy_text) if policy_text.strip() else []
    doc_sig = policy_text[:300]
    doc_language = "English"
    if sections and api_key:
        if doc_sig not in st.session_state.doc_lang_cache:
            st.session_state.doc_lang_cache[doc_sig] = detect_language(api_key, policy_text)
        doc_language = st.session_state.doc_lang_cache[doc_sig]
        st.caption(f"{len(sections)} clauses indexed | Detected: {doc_language}")

    st.divider()
    if st.button("Run Risk Audit", type="primary", use_container_width=True, disabled=(not sections or not api_key or not valid_language)):
        with st.spinner(f"Auditing {doc_language} clauses (output in {output_language})..."):
            st.session_state.audit_data = scan_for_red_flags(api_key, sections, doc_language, output_language)

    if st.button("Reset", use_container_width=True):
        st.session_state.messages = []
        st.session_state.audit_data = None
        st.session_state.active_citation = None
        st.rerun()

# --- Main Two-Pane Workspace ---
if not api_key:
    st.error("API key not found.")
elif not valid_language:
    st.error("Error: Invalid language. Please select or enter a valid language in the sidebar.")
elif not sections:
    st.info("Select or paste a policy document in the sidebar to begin.")
else:
    flagged_headers = st.session_state.audit_data[4] if st.session_state.audit_data else set()
    left_pane, right_pane = st.columns([1.3, 1.0], gap="large")

    # LEFT PANE: Scrollable Redline Document Viewer
    with left_pane:
        st.markdown("**Document Viewer**")
        with st.container(height=600, border=True):
            for sec in sections:
                safe_header = html.escape(sec["header"])
                body_clean = re.sub(r"^\[.*?\]\s*", "", sec["text"]).strip()
                safe_body = html.escape(body_clean).replace("\n", "<br>")

                if st.session_state.active_citation == sec["header"]:
                    css_class = "doc-sec-cited"
                    badge = '<span class="tag-cited">Active Citation</span>'
                elif sec["header"] in flagged_headers:
                    css_class = "doc-sec-flagged"
                    badge = '<span class="tag-flagged">Flagged Clause</span>'
                else:
                    css_class = "doc-sec"
                    badge = ""

                st.markdown(
                    f'<div class="{css_class}">'
                    f'<div class="doc-header"><span>{safe_header}</span>{badge}</div>'
                    f'<div class="doc-body">{safe_body}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # RIGHT PANE: Risk Inspector & Contract Assistant
    with right_pane:
        st.markdown("**Inspector &amp; Assistant**")
        if st.session_state.audit_data:
            score, verdict, summary, flags_md, _ = st.session_state.audit_data
            st.markdown(render_risk_bar(score, verdict, summary), unsafe_allow_html=True)
            with st.expander("Rubric Breakdown & Flagged Issues", expanded=True):
                st.markdown(flags_md)
        else:
            st.markdown(
                '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:1rem; margin-bottom:0.75rem; color:#64748B; font-size:0.88rem;">'
                'Click <b>Run Risk Audit</b> in the sidebar to score the policy against the 100-point consumer rubric.'
                '</div>',
                unsafe_allow_html=True
            )

        st.markdown("**Contract Assistant**")
        q_c1, q_c2, q_c3 = st.columns(3)
        pending_question = None
        if q_c1.button("Data sharing?", use_container_width=True):
            pending_question = "Can they sell or share my personal data?"
        if q_c2.button("Refunds?", use_container_width=True):
            pending_question = "Can I get a refund if I cancel?"
        if q_c3.button("Arbitration?", use_container_width=True):
            pending_question = "Can I take them to court or join a class action?"

        with st.container(height=250, border=True):
            if not st.session_state.messages:
                st.caption(f"Ask a question in any language (feedback will be in {output_language}).")
            for msg in st.session_state.messages:
                role_label = "You" if msg["role"] == "user" else "PolicyGuard"
                st.markdown(f"**{role_label}:** {msg['content']}")
                if "clause" in msg:
                    st.caption(f"Cited: {msg['clause']['header']} (Match: {msg['score']:.2f})")

        with st.form("qa_form", clear_on_submit=True):
            in_col, btn_col = st.columns([4, 1])
            typed_question = in_col.text_input("Question", placeholder="Ask about this policy in any language...", label_visibility="collapsed")
            submitted = btn_col.form_submit_button("Ask", use_container_width=True)
            if submitted and typed_question.strip():
                pending_question = typed_question.strip()

        if pending_question:
            st.session_state.messages.append({"role": "user", "content": pending_question})
            with st.spinner("Searching clauses..."):
                search_query = translate_query(api_key, pending_question, doc_language)
                matches = find_relevant_clauses(search_query, sections, top_k=1)
                best_score, best_clause = matches[0]
                answer = generate_explanation(api_key, pending_question, best_clause, output_language)
                st.session_state.active_citation = best_clause["header"]

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "clause": best_clause,
                "score": best_score
            })
            st.rerun()