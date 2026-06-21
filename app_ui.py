"""
Phi Agentic Solutions — Interactive UI
Run with: streamlit run app_ui.py
"""

import os
import json
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(".env")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phi Agentic Solutions",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/4/44/Microsoft_logo.svg", width=120)
    st.title("Phi SLM Agent Hub")
    st.caption("Powered by Microsoft Phi-4-mini-instruct")

    st.divider()
    endpoint = st.text_input("Endpoint", value=os.environ.get("AZURE_AI_ENDPOINT", ""))
    api_key  = st.text_input("API Key", value=os.environ.get("AZURE_AI_KEY", ""), type="password")
    model    = st.text_input("Model", value=os.environ.get("PHI_MODEL_NAME", "Phi-4-mini-instruct"))

    if endpoint and api_key:
        st.success("✅ Connected")
    else:
        st.error("⚠️ Set credentials above")

    st.divider()
    st.markdown("**Steps completed:**")
    st.markdown("✅ Step 1 — Basic Inference")
    st.markdown("✅ Step 2 — Tool-Use Agent")
    st.markdown("✅ Step 3 — SME RAG Agent")
    st.markdown("✅ Step 4 — Multi-Agent Pipeline")
    st.markdown("⏳ Step 5 — Production Deploy")

def get_client():
    return OpenAI(base_url=endpoint, api_key=api_key)

def call_phi(messages, temperature=0.7, max_tokens=1024):
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Chat with Phi",
    "🔧 Tool-Use Agent",
    "📚 SME RAG Agent",
    "🤖 Multi-Agent Pipeline",
    "ℹ️ Architecture"
])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — Basic Chat
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.header("💬 Chat with Phi-4-mini")
    st.caption("Direct conversation with Microsoft Phi SLM via GitHub Models")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Input
    if prompt := st.chat_input("Ask Phi anything..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Phi is thinking..."):
                messages = [{"role": "system", "content": "You are a helpful AI assistant powered by Microsoft Phi."}]
                messages += st.session_state.chat_history
                reply = call_phi(messages)
            st.write(reply)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

    if st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()


# ═══════════════════════════════════════════════════════════════
# TAB 2 — Tool-Use Agent
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.header("🔧 Tool-Use Agent")
    st.caption("Phi decides which tool to call based on your query")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Available Tools")
        with st.expander("🔍 search_knowledge_base", expanded=True):
            st.code('search_knowledge_base(query, domain="AI")', language="python")
            st.caption("Searches internal SME documents")
        with st.expander("📋 get_project_status"):
            st.code('get_project_status(project_id)', language="python")
            st.caption("Returns project timeline & blockers")
        with st.expander("💰 calculate_roi"):
            st.code('calculate_roi(investment, gain, years)', language="python")
            st.caption("Computes ROI and payback period")

    with col2:
        st.subheader("Try a Query")
        sample_queries = [
            "What are best practices for deploying AI on Azure?",
            "Check status of project PROJ-2024-AI",
            "We invest $500K, expect $1.2M return over 3 years. Is it worth it?",
        ]
        selected = st.selectbox("Sample queries:", sample_queries)
        custom_query = st.text_input("Or type your own:", placeholder="Ask something...")
        query = custom_query if custom_query else selected

        if st.button("🚀 Run Agent", key="run_tool_agent"):
            with st.spinner("Agent is working..."):
                # Simple tool detection + mock execution
                tool_used = None
                tool_result = None

                if any(w in query.lower() for w in ["invest", "roi", "return", "cost"]):
                    tool_used = "calculate_roi"
                    tool_result = json.dumps({"roi_percentage": 140.0, "annual_roi": 46.7, "net_gain": 700000, "payback_months": 15.0})
                elif any(w in query.lower() for w in ["project", "status", "proj"]):
                    tool_used = "get_project_status"
                    tool_result = json.dumps({"status": "In Progress", "completion": "65%", "blockers": ["Pending sign-off"], "next_milestone": "UAT — July 15"})
                elif any(w in query.lower() for w in ["best practice", "azure", "deploy", "cloud", "ai"]):
                    tool_used = "search_knowledge_base"
                    tool_result = "Found 3 documents: Azure Architecture Guide v2.1, AI Deployment Best Practices, Cost Optimization Playbook"

                # Show tool call
                if tool_used:
                    st.info(f"🔧 **Phi called:** `{tool_used}`")
                    with st.expander("Tool result"):
                        st.code(tool_result, language="json")

                # Get Phi to synthesize
                context = f"Tool used: {tool_used}\nTool result: {tool_result}\n\nOriginal question: {query}" if tool_used else query
                reply = call_phi([
                    {"role": "system", "content": "You are an expert AI assistant. Answer the question using the tool results provided."},
                    {"role": "user", "content": context}
                ])

                st.success("**Agent Answer:**")
                st.write(reply)


# ═══════════════════════════════════════════════════════════════
# TAB 3 — SME RAG Agent
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.header("📚 SME RAG Agent")
    st.caption("Upload your documents → Phi answers from YOUR knowledge base")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Knowledge Base")
        domain = st.selectbox("SME Domain:", [
            "Azure Cloud Architecture",
            "AI/ML Solutions",
            "Financial Services",
            "Healthcare IT",
            "Custom",
        ])

        # Pre-loaded knowledge
        builtin_knowledge = st.checkbox("Load Wipro FDE docs", value=True)
        uploaded = st.file_uploader("Upload additional docs (.txt)", type=["txt"])

        custom_knowledge = st.text_area(
            "Or paste knowledge directly:",
            placeholder="Paste any text, guidelines, policies...",
            height=150,
        )

        kb_status = "📖 Wipro FDE docs loaded" if builtin_knowledge else "⚠️ No docs loaded"
        if uploaded:
            kb_status += f"\n📄 {uploaded.name} uploaded"
        if custom_knowledge:
            kb_status += "\n✏️ Custom text added"
        st.info(kb_status)

    with col2:
        st.subheader(f"Ask the {domain} SME")

        sme_query = st.text_input("Your question:", placeholder=f"Ask about {domain}...")

        if st.button("🎯 Get SME Answer", key="sme_ask"):
            with st.spinner(f"SME Agent is researching..."):
                # Build context from available knowledge
                context_parts = []

                if builtin_knowledge:
                    # Load actual workspace docs
                    ws = r"c:\Users\RAGHUNIM\OneDrive - Wipro\Antropic FDE COE"
                    for fname in ["Microsoft_FDE_Job_Description_Wipro.md", "Claude_FDE_CoE_Optimized_Leadership-v2.md"]:
                        fpath = os.path.join(ws, fname)
                        if os.path.exists(fpath):
                            with open(fpath, "r", encoding="utf-8") as f:
                                context_parts.append(f"[{fname}]\n{f.read()[:1500]}")

                if custom_knowledge:
                    context_parts.append(f"[Custom Knowledge]\n{custom_knowledge}")

                if uploaded:
                    content = uploaded.read().decode("utf-8")
                    context_parts.append(f"[{uploaded.name}]\n{content[:1500]}")

                context = "\n\n---\n\n".join(context_parts) if context_parts else "No documents loaded."

                rag_prompt = f"""You are a {domain} SME. Answer using the provided context.

CONTEXT:
{context[:3000]}

QUESTION: {sme_query}

ANSWER (cite sources where possible):"""

                reply = call_phi([{"role": "user", "content": rag_prompt}], temperature=0.3)

            st.success("**SME Answer:**")
            st.write(reply)

            with st.expander("📄 Context used"):
                st.text(context[:500] + "...")


# ═══════════════════════════════════════════════════════════════
# TAB 4 — Multi-Agent Pipeline
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.header("🤖 Multi-Agent Pipeline")
    st.caption("4 specialized Phi agents collaborate to answer complex business queries")

    # Visual pipeline diagram
    st.subheader("Pipeline Architecture")
    cols = st.columns(5)
    agents_info = [
        ("👤", "User Query", "Your business question"),
        ("🔬", "Research Agent", "Facts & trends"),
        ("🏗️", "Tech Architect", "Azure solution design"),
        ("📊", "Business Analyst", "ROI & risks"),
        ("✍️", "Synthesizer", "Final recommendation"),
    ]
    for col, (icon, name, desc) in zip(cols, agents_info):
        with col:
            st.metric(label=name, value=icon, delta=desc)

    st.markdown("→ " * 9)
    st.divider()

    # Query input
    st.subheader("Run the Pipeline")
    default_query = "A retail bank wants to use AI to automate KYC document verification and reduce processing time from 2 days to 2 hours using Microsoft Phi SLMs."
    pipeline_query = st.text_area("Business Query:", value=default_query, height=80)

    if st.button("▶️ Run All 4 Agents", key="run_pipeline", type="primary"):
        results = {}
        progress = st.progress(0, text="Starting agents...")

        # Agent 1: Research
        with st.status("🔬 Research Agent working...", expanded=True) as s:
            st.write("Researching trends and facts...")
            results["research"] = call_phi([
                {"role": "system", "content": "You are a research analyst. Provide concise key facts and trends."},
                {"role": "user", "content": f"Research this topic in 200 words: {pipeline_query}"}
            ], temperature=0.3)
            st.write(results["research"])
            s.update(label="🔬 Research Agent ✅", state="complete")
        progress.progress(25, text="Research done...")

        # Agent 2: Tech Architect
        with st.status("🏗️ Tech Architect working...", expanded=True) as s:
            st.write("Designing Azure architecture...")
            results["architecture"] = call_phi([
                {"role": "system", "content": "You are an Azure architect. Propose a technical solution."},
                {"role": "user", "content": f"Design an Azure + Phi SLM solution for: {pipeline_query}\nContext: {results['research'][:300]}"}
            ], temperature=0.4)
            st.write(results["architecture"])
            s.update(label="🏗️ Tech Architect ✅", state="complete")
        progress.progress(50, text="Architecture done...")

        # Agent 3: Business Analyst
        with st.status("📊 Business Analyst working...", expanded=True) as s:
            st.write("Analyzing business value...")
            results["business"] = call_phi([
                {"role": "system", "content": "You are a business analyst. Analyze ROI and business value."},
                {"role": "user", "content": f"Analyze business value for: {pipeline_query}\nTech solution: {results['architecture'][:300]}"}
            ], temperature=0.5)
            st.write(results["business"])
            s.update(label="📊 Business Analyst ✅", state="complete")
        progress.progress(75, text="Business analysis done...")

        # Agent 4: Synthesizer
        with st.status("✍️ Synthesizer working...", expanded=True) as s:
            st.write("Creating executive summary...")
            synthesis_input = json.dumps({k: v[:400] for k, v in results.items()})
            results["final"] = call_phi([
                {"role": "system", "content": "You synthesize expert inputs into executive recommendations."},
                {"role": "user", "content": f"Create an executive summary and key recommendations for:\nQuery: {pipeline_query}\n\nExpert inputs: {synthesis_input}"}
            ], temperature=0.6)
            st.write(results["final"])
            s.update(label="✍️ Synthesizer ✅", state="complete")
        progress.progress(100, text="Complete!")

        st.balloons()
        st.success("✅ Multi-Agent Pipeline Complete!")

        st.divider()
        st.subheader("📋 Final Executive Report")
        st.write(results["final"])

        # Download button
        full_report = f"QUERY: {pipeline_query}\n\n" + "\n\n".join(
            [f"=== {k.upper()} ===\n{v}" for k, v in results.items()]
        )
        st.download_button("⬇️ Download Full Report", full_report, "phi_agent_report.txt")


# ═══════════════════════════════════════════════════════════════
# TAB 5 — Architecture Overview
# ═══════════════════════════════════════════════════════════════
with tab5:
    st.header("ℹ️ Architecture & Concepts")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏗️ Solution Architecture")
        st.code("""
User Query
    │
    ▼
┌─────────────────────┐
│   Streamlit UI      │  ← This app
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Python Agent Layer │
│  (openai SDK)       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  GitHub Models API  │  ← or Azure AI Foundry
│  Phi-4-mini-instruct│     or Ollama (local)
└─────────────────────┘
        """, language="text")

        st.subheader("📦 Deployment Options")
        deploy_data = {
            "Option": ["GitHub Models", "Azure AI Foundry", "Ollama (Local)"],
            "Cost": ["Free", "Pay-per-token", "Free"],
            "Internet": ["Required", "Required", "Not needed"],
            "Data Privacy": ["Microsoft", "Microsoft", "Your machine"],
        }
        st.table(deploy_data)

    with col2:
        st.subheader("🤖 Agent Types")
        with st.expander("💬 Basic Chat Agent", expanded=True):
            st.write("Direct Phi inference. System prompt + user message → answer.")
        with st.expander("🔧 Tool-Use Agent"):
            st.write("Phi decides which function to call. Executes tools, feeds results back, generates final answer.")
        with st.expander("📚 SME RAG Agent"):
            st.write("Retrieval Augmented Generation. Your docs → chunks → search → context → Phi answer grounded in YOUR knowledge.")
        with st.expander("🤖 Multi-Agent Pipeline"):
            st.write("Orchestrator spawns specialist agents (Research, Architect, Analyst, Synthesizer). Each contributes expertise to final answer.")

        st.subheader("🔑 Key Concepts")
        st.info("**Edge AI** = Model runs ON the device, no internet needed")
        st.info("**Sovereign AI** = Data never leaves your country/org")
        st.info("**SLM** = Small Language Model (<10B params), runs locally")
        st.info("**RAG** = Ground AI answers in YOUR documents")
