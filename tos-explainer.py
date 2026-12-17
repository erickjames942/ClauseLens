import os
import math
import re
from collections import Counter

try:
    from groq import Groq
except ImportError:
    Groq = None

# ==========================================================
# LEAVE EMPTY - set the GROQ_API_KEY environment variable instead
# ==========================================================
API_KEY = ""

# Common legal traps and scam indicators used by the RAG scanner
RED_FLAG_TOPICS = [
    "hidden fees automatic renewal subscription charge non-refundable",
    "sell personal data share information third party advertisers",
    "binding arbitration waive right to sue class action lawsuit",
    "perpetual royalty-free irrevocable license user content photos",
    "change terms without notice terminate delete account data"
]

# Default Sample Policy (used if you select Option 1)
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

def split_into_sections(raw_text):
    """Splits policy text into distinct sections by paragraph or headers."""
    raw_sections = raw_text.strip().split("\n\n")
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
    """Normalizes text into lowercase words."""
    return re.findall(r"\w+", text.lower())

def score_similarity(query_words, section_words):
    """Calculates cosine similarity between query and section text."""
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
    """Ranks clauses and returns the most relevant matches."""
    q_tokens = tokenize(query)
    scored = []
    for section in sections:
        s_tokens = tokenize(section["text"])
        score = score_similarity(q_tokens, s_tokens)
        scored.append((score, section))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]

def get_active_model(client):
    """Auto-detects an available text model on the Groq account."""
    all_models = [m.id for m in client.models.list().data]
    standard_models = [
        m for m in all_models
        if any(brand in m.lower() for brand in ["llama", "gemma", "mixtral", "deepseek", "qwen"])
        and "guard" not in m.lower()
        and "vision" not in m.lower()
    ]
    return standard_models[0] if standard_models else all_models[0]

def scan_for_red_flags(api_key, sections):
    """Uses RAG to retrieve suspicious clauses and audits them for risks or scams."""
    if not Groq:
        return "Error: 'groq' package not installed. Run 'pip install groq' first."

    # 1. Retrieve candidate risky clauses using our RED_FLAG_TOPICS
    flagged_clauses = {}
    for topic in RED_FLAG_TOPICS:
        matches = find_relevant_clauses(topic, sections, top_k=1)
        if matches:
            score, clause = matches[0]
            if score > 0.05:
                flagged_clauses[clause["header"]] = clause["text"]

    # Fallback: if no specific keywords matched, inspect the first 5 sections
    if not flagged_clauses:
        for sec in sections[:5]:
            flagged_clauses[sec["header"]] = sec["text"]

    combined_clauses = "\n\n".join(flagged_clauses.values())

    client = Groq(api_key=api_key)
    chosen_model = get_active_model(client)

    system_instruction = (
        "You are a consumer protection auditor and fraud analyst. "
        "Your job is to inspect Terms of Service clauses and spot predatory, risky, or scam-like terms.\n\n"
        "Output format:\n"
        "1. **Overall Risk Verdict:** [Safe / Caution / High Risk / Potential Scam] with a 1-sentence summary.\n"
        "2. **Red Flags Detected:** Bullet list of risky or unfair clauses found (quote the exact phrase and explain the risk in plain English).\n"
        "3. **Scam / Predatory Indicators:** Note any signs of deceptive billing, hidden fees, data exploitation, or missing legal accountability. If none, state 'No obvious scam indicators found in these clauses.'\n\n"
        "Base your audit STRICTLY on the provided clauses."
    )

    user_prompt = f"""Audit the following extracted policy clauses for consumer risks or scam indicators:

{combined_clauses}"""

    response = client.chat.completions.create(
        model=chosen_model,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

def generate_explanation(api_key, user_question, context_clause):
    """Sends a retrieved clause to the LLM for plain-English Q&A."""
    if not Groq:
        return "Error: 'groq' package not installed. Run 'pip install groq' first."

    client = Groq(api_key=api_key)
    chosen_model = get_active_model(client)

    system_instruction = (
        "You are an expert consumer rights advocate. Your job is to translate complex legal terms "
        "into clear, transparent answers for everyday users.\n\n"
        "Guidelines:\n"
        "1. Base your answer STRICTLY on the provided policy clause.\n"
        "2. Start with a direct 1-sentence answer (Yes / No / Under specific conditions).\n"
        "3. Provide a 2-3 sentence plain-English explanation.\n"
        "4. Quote the exact sentence from the policy supporting your answer.\n"
        "5. Assign a Consumer Risk Level: [Low], [Medium], or [High] with a brief justification."
    )

    user_prompt = f"""Relevant Policy Clause:
{context_clause['text']}

User Question:
{user_question}"""

    response = client.chat.completions.create(
        model=chosen_model,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

# Main Program Loop
if __name__ == "__main__":
    if API_KEY and API_KEY != "PASTE_YOUR_GROQ_API_KEY_HERE":
        key = API_KEY
    else:
        key = os.getenv("GROQ_API_KEY") or input("Enter your Groq API key: ").strip()

    print("\n=== How would you like to provide the policy? ===")
    print("1. Use default sample policy")
    print("2. Load a .txt file from your computer")
    print("3. Paste policy text directly into the terminal")
    choice = input("Select an option (1, 2, or 3) [default: 1]: ").strip()

    if choice == "2":
        file_path = input("\nEnter the path to your .txt file: ").strip().strip('"')
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                policy_text = f.read()
            print(f"Loaded file successfully! ({len(policy_text)} characters)")
        except Exception as e:
            print(f"Error loading file ({e}). Falling back to sample policy.")
            policy_text = SAMPLE_POLICY
    elif choice == "3":
        print("\nPaste your policy text below. When finished, type 'END' on a new line and press Enter:")
        lines = []
        while True:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)
        policy_text = "\n".join(lines)
        if not policy_text.strip():
            print("No text entered. Using sample policy.")
            policy_text = SAMPLE_POLICY
    else:
        policy_text = SAMPLE_POLICY

    sections = split_into_sections(policy_text)
    print(f"\nDocument indexed into {len(sections)} clauses!")

    # Automatic Red-Flag & Scam Scan
    if key:
        print("\nScanning policy for risky clauses and scam indicators...\n")
        audit_report = scan_for_red_flags(key, sections)
        print("==========================================")
        print("      AUTOMATIC RISK & SCAM AUDIT")
        print("==========================================")
        print(audit_report)
        print("==========================================\n")

    # Interactive Q&A Loop
    while True:
        question = input("\nAsk a follow-up question about the policy (or type 'exit'): ").strip()
        if not question or question.lower() == "exit":
            print("Session ended.")
            break

        top_matches = find_relevant_clauses(question, sections, top_k=1)
        best_score, best_clause = top_matches[0]

        print(f"\n[Retrieved: {best_clause['header']} (Match Score: {best_score:.2f})]")

        if key:
            print("Analyzing with AI...\n")
            explanation = generate_explanation(key, question, best_clause)
            print("=== AI Consumer Rights Breakdown ===")
            print(explanation)
        else:
            print(f"Retrieved Clause:\n\"{best_clause['text']}\"")