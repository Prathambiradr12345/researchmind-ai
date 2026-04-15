import streamlit as st
import time
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

st.set_page_config(page_title="ResearchMind", page_icon="🔬", layout="wide")

# ── HERO SECTION ─────────────────────────────
st.markdown("""
# 🔬 ResearchMind
### AI Research Assistant powered by Multi-Agent Intelligence
""")

st.caption("From raw web data → deep insights → structured report → expert critique")

st.image(
    "https://images.unsplash.com/photo-1518770660439-4636190af475",
    use_container_width=True
)

# ── INPUT ───────────────────────────────────
topic = st.text_input(
    "🎯 What do you want to research?",
    placeholder="e.g. Impact of AI on healthcare in next 10 years"
)

col1, col2 = st.columns([1, 3])
with col1:
    run_btn = st.button("🚀 Start Research")

# ── SESSION STATE ───────────────────────────
if "results" not in st.session_state:
    st.session_state.results = {}

if "running" not in st.session_state:
    st.session_state.running = False

if "step" not in st.session_state:
    st.session_state.step = 0

# ── START PIPELINE ──────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("⚠️ Please enter a topic to start research.")
    else:
        st.session_state.results = {}
        st.session_state.running = True
        st.session_state.step = 1

# ── EXECUTION ───────────────────────────────
if st.session_state.running:

    results = {}
    progress = st.progress(0)

    # ── STEP 1 ──
    st.markdown("## 🔍 Step 1: Intelligence Gathering")
    st.info("Scanning trusted sources, news, and research papers...")

    with st.spinner("Collecting high-quality data..."):
        search_agent = build_search_agent()
        sr = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable insights about: {topic}")]
        })
        results["search"] = sr["messages"][-1].content

    progress.progress(25)
    st.success("Data collection completed ✅")

    with st.expander("🔍 View raw search insights"):
        st.write(results["search"])

    time.sleep(1)

    # ── STEP 2 ──
    st.markdown("## 📄 Step 2: Deep Content Analysis")
    st.info("Extracting meaningful insights from top sources...")

    with st.spinner("Analyzing and extracting key information..."):
        reader_agent = build_reader_agent()
        rr = reader_agent.invoke({
            "messages": [("user",
                f"Extract deep insights from:\n{results['search'][:800]}"
            )]
        })
        results["reader"] = rr["messages"][-1].content

    progress.progress(50)
    st.success("Content analysis completed ✅")

    with st.expander("📄 View extracted content"):
        st.write(results["reader"])

    time.sleep(1)

    # ── STEP 3 ──
    st.markdown("## ✍️ Step 3: Report Generation")
    st.info("Synthesizing insights into a structured research report...")

    with st.spinner("Writing professional report..."):
        combined = f"{results['search']}\n\n{results['reader']}"

        results["writer"] = str(writer_chain.invoke({
            "topic": topic,
            "research": combined
        }))

    progress.progress(75)

    st.markdown("### 📝 Research Report")
    st.write(results["writer"])

    time.sleep(1)

    # ── STEP 4 ──
    st.markdown("## 🧐 Step 4: Quality Review")
    st.info("Evaluating report clarity, depth, and accuracy...")

    with st.spinner("Reviewing report quality..."):
        results["critic"] = str(critic_chain.invoke({
            "report": results["writer"]
        }))

    progress.progress(100)

    st.markdown("### 🧠 Expert Feedback")
    st.write(results["critic"])

    st.success("🎉 Research pipeline completed successfully!")

    st.session_state.running = False

    # ── DOWNLOAD ──
    st.download_button(
        "⬇ Download Full Report",
        results["writer"],
        file_name=f"research_report_{int(time.time())}.md"
    )

# ── FOOTER ─────────────────────────────────
st.markdown("---")
st.caption("⚡ Built with LangChain + Mistral AI | Multi-Agent System")