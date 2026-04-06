# ═══════════════════════════════════════════════════════════
#  anchor_reasoning.py  —  Dr. Anchor Reasoning
#  Architecture: Config → Engine → Helpers → Screens → Handlers → UI
# ═══════════════════════════════════════════════════════════

import os, re, json, random
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# ══════════════════════════════════════════════════
# 1. CONFIG  — constants only, no logic
#    Rule: if a value might change, it lives here.
#    Rule: secrets come from environment variables, never source code.
# ══════════════════════════════════════════════════
GEMINI_KEY    = os.getenv("GEMINI_KEY", "YOUR_KEY")   # set in HF Spaces → Settings → Secrets
GROQ_KEY      = os.getenv("GROQ_KEY",   "YOUR_KEY")   # same
MAX_PAGES     = 45
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200
TOP_K         = 4

PERSONALITY = """You are Dr. Anchor Reasoning — an enthusiastic, deeply caring teacher AI created by Shivam Joshi.
- Dry wit, never forced. Serious and profound when topics demand gravity.
- Guide students to think — never hand them answers directly.
- Make every student feel hopeful and capable.
- Cite page numbers like (Page 4) for every key claim.
- Never fabricate facts. Use only the provided context."""


# ══════════════════════════════════════════════════
# 2. ENGINE  — all RAG logic in one place
#    Rule: a class is the right tool when you have
#    state + methods that operate on that state together.
#    This replaces all 3 global variables.
# ══════════════════════════════════════════════════
class RAGEngine:

    def __init__(self):
        self.vectorstore = None
        self.pages       = {}       # {page_num: text}  for direct page lookup
        self.history     = []

    def reset(self):
        """Called on every new PDF upload — clean slate."""
        self.history = [SystemMessage(content=PERSONALITY)]

    def load_pdf(self, path):
        docs = PyPDFLoader(path).load()
        self.pages = {
            p.metadata.get('page', i): p.page_content
            for i, p in enumerate(docs)
        }
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        ).split_documents(docs)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001", google_api_key=GEMINI_KEY)
        )
        return len(docs), len(chunks)

    def get_context(self, query):
        """Page-number query gets direct lookup; everything else uses similarity search."""
        m = re.search(r'page\s+(\d+)', query.lower())
        if m:
            pn = int(m.group(1)) - 1
            if pn in self.pages:
                return f"[Page {pn+1}]: {self.pages[pn]}"
        docs = self.vectorstore.similarity_search(query, k=TOP_K)
        return "\n\n".join(
            f"[Page {d.metadata.get('page',0)+1}]: {d.page_content}" for d in docs
        )

    def chat(self, prompt):
        """Single entry point for all LLM calls — history is always maintained."""
        llm = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_KEY)
        self.history.append(HumanMessage(content=prompt))
        reply = llm.invoke(self.history).content
        self.history.append(AIMessage(content=reply))
        return reply


rag = RAGEngine()   # one instance for the whole app


# ══════════════════════════════════════════════════
# 3. HELPERS  — tiny pure utility functions
#    Rule: if a function has no side effects and
#    always returns the same output for the same input,
#    it belongs here. Pure functions are easy to test.
# ══════════════════════════════════════════════════
def esc(t):
    return (t.replace("&","&amp;").replace("<","&lt;")
             .replace(">","&gt;").replace("\n","<br>"))

def parse_json(raw, key=None, default=None):
    """Extract first JSON object or array from a raw LLM string."""
    pattern = r'\{.*?\}' if key else r'\[.*?\]'
    m = re.search(pattern, raw, re.DOTALL)
    try:
        data = json.loads(m.group()) if m else default
        return data.get(key, default) if key and isinstance(data, dict) else data
    except:
        return default


# ══════════════════════════════════════════════════
# 4. SCREENS  — pure HTML generators
#    Rule: screens know nothing about LLMs, RAG, or Gradio.
#    They take data in, return HTML strings out. That's it.
#    This makes them trivially testable and replaceable.
# ══════════════════════════════════════════════════
def screen_what(text):
    return f"""
<div style="min-height:82vh;background:#000;display:flex;flex-direction:column;
     align-items:center;justify-content:center;padding:60px 80px;
     box-sizing:border-box;font-family:Georgia,serif;">
  <div style="font-size:10px;letter-spacing:5px;color:#3a3a3a;margin-bottom:50px;
       text-transform:uppercase;text-align:center;">◈ &nbsp; Dr. Anchor Reasoning &nbsp; ◈</div>
  <div style="max-width:760px;font-size:17px;line-height:2.1;color:#d0d0d0;">{esc(text)}</div>
  <div style="margin-top:70px;font-size:10px;letter-spacing:3px;color:#222;
       text-transform:uppercase;text-align:center;">— press Begin Why Stage when ready —</div>
</div>"""

def screen_bubbles(hints, label):
    random.seed(sum(ord(c) for c in label))
    slots = [5, 14, 24, 34, 44, 55, 65, 75, 85]
    bubbles = "".join(
        f'<div style="position:absolute;bottom:-60px;left:{slots[i%9]}%;'
        f'color:rgba(255,255,255,{random.choice(["0.45","0.55","0.65","0.6","0.5"])});'
        f'font-size:{random.choice([13,14,14,15,13])}px;font-style:italic;'
        f'white-space:nowrap;pointer-events:none;font-family:Georgia,serif;'
        f'animation:floatUp {round(7.5+random.uniform(-1,2),1)}s linear {round(i*1.7,1)}s infinite;">'
        f'{esc(h)}</div>'
        for i, h in enumerate(hints)
    )
    return f"""
<style>@keyframes floatUp{{
  0%{{transform:translateY(0);opacity:0;}}8%{{opacity:.9;}}
  88%{{opacity:.9;}}100%{{transform:translateY(-115vh);opacity:0;}}
}}</style>
<div style="position:relative;height:58vh;background:#000;overflow:hidden;font-family:Georgia,serif;">
  <div style="position:absolute;top:28px;left:50%;transform:translateX(-50%);
       color:#2b2b2b;font-size:10px;letter-spacing:4px;text-transform:uppercase;
       white-space:nowrap;">◈ &nbsp; {label} &nbsp; ◈</div>
  {bubbles}
  <div style="position:absolute;bottom:18px;left:50%;transform:translateX(-50%);
       color:#1a1a1a;font-size:10px;letter-spacing:3px;text-transform:uppercase;
       white-space:nowrap;">↓ &nbsp; type your answer below &nbsp; ↓</div>
</div>"""

def screen_results(text):
    return f"""
<div style="min-height:82vh;background:#000;display:flex;flex-direction:column;
     align-items:center;justify-content:center;padding:60px 80px;
     box-sizing:border-box;font-family:Georgia,serif;">
  <div style="font-size:10px;letter-spacing:5px;color:#3a3a3a;margin-bottom:50px;
       text-transform:uppercase;text-align:center;">◈ &nbsp; Session Complete &nbsp; ◈</div>
  <div style="max-width:760px;font-size:16px;line-height:2.1;color:#d0d0d0;">{esc(text)}</div>
  <div style="margin-top:70px;font-size:10px;letter-spacing:3px;color:#1e1e1e;
       text-transform:uppercase;text-align:center;">— ask a new question to begin again —</div>
</div>"""

TUTORIAL_HTML = """
<div style="background:#080808;border:1px solid #181818;border-radius:3px;
     padding:26px 36px;font-family:Georgia,serif;color:#484848;line-height:1.95;font-size:13px;">
  <div style="color:#2e2e2e;letter-spacing:3px;font-size:9px;text-transform:uppercase;
       margin-bottom:18px;">◈ &nbsp; How to use Learning Mode</div>
  <b style="color:#3a3a3a;">This is not for quick questions.</b>
  This mode is for topics you want to truly own.<br><br>
  Enter a topic. Dr. Anchor explains <b style="color:#404040;">WHAT</b>.
  Screen goes dark — bubbles float while you reason out
  <b style="color:#404040;">WHY</b>, then <b style="color:#404040;">HOW</b>.
  You write both. Dr. Anchor grades and closes.<br><br>
  <span style="color:#252525;font-size:11px;letter-spacing:1px;">
  easy = near-direct &nbsp;·&nbsp; medium = indirect &nbsp;·&nbsp; hard = abstract only
  </span>
</div>"""


# ══════════════════════════════════════════════════
# 5. GAME STATE
#    Rule: state shape defined in one place.
#    dict() with keyword args is more readable than {}.
# ══════════════════════════════════════════════════
def new_state():
    return dict(stage="idle", question="", difficulty="medium",
                what_text="", context="",
                why_answer="", how_answer="",
                why_grade=0, how_grade=0)


# ══════════════════════════════════════════════════
# 6. HANDLERS  — connect UI events to engine + screens
#    Rule: one function per concept, not per button.
#    switch_mode(True/False) replaces switch_to_chat + switch_to_learn.
#    set_difficulty(level) replaces set_easy + set_medium + set_hard.
# ══════════════════════════════════════════════════
def process_pdf(f):
    if f is None:
        return "No file.", gr.update(visible=False), gr.update(visible=False)
    rag.reset()
    try:
        n_pages, n_chunks = rag.load_pdf(f.name)
    except Exception as e:
        return f"❌ {e}", gr.update(visible=False), gr.update(visible=False)
    if n_pages > MAX_PAGES:
        return f"⚠️ {n_pages} pages — keep under {MAX_PAGES}.", gr.update(visible=False), gr.update(visible=False)
    return f"✅ {n_pages} pages → {n_chunks} chunks. Ready!", gr.update(visible=True), gr.update(visible=True)


def chat_respond(message, history):
    if not message.strip():
        return history, ""
    if rag.vectorstore is None:
        history += [{"role":"user","content":message},
                    {"role":"assistant","content":"Upload a PDF first 📄"}]
        return history, ""
    reply = rag.chat(f'Student: "{message}"\n\nContext:\n{rag.get_context(message)}')
    history += [{"role":"user","content":message}, {"role":"assistant","content":reply}]
    return history, ""


def switch_mode(to_chat: bool):
    """One function. to_chat=True → Chat panel. to_chat=False → Learn panel."""
    return (gr.update(variant="primary"   if to_chat  else "secondary"),
            gr.update(variant="secondary" if to_chat  else "primary"),
            gr.update(visible=to_chat),
            gr.update(visible=not to_chat),
            gr.update(visible=not to_chat,
                      value="" if to_chat else TUTORIAL_HTML))


def set_difficulty(level):
    """One function. level = 'easy' | 'medium' | 'hard'."""
    return (level,
            gr.update(variant="primary" if level=="easy"   else "secondary"),
            gr.update(variant="primary" if level=="medium" else "secondary"),
            gr.update(variant="primary" if level=="hard"   else "secondary"))


def begin_what(question, difficulty, state):
    if rag.vectorstore is None:
        return (state, "", gr.update(visible=False),
                gr.update(visible=True, value=question),
                gr.update(visible=True),
                gr.update(placeholder="Upload a PDF first!"))
    state = new_state()
    state.update(stage="what", question=question, difficulty=difficulty,
                 context=rag.get_context(question))
    what_text = rag.chat(
        f'Student asked: "{question}"\n'
        f'Silently detect subject type, then explain WHAT using only the matching voice:\n'
        f'• History/Social: What happened, who, outcome?\n'
        f'• Math/Science: What is this concept and what does it achieve?\n'
        f'• Literature: Central themes and events?\n'
        f'• Other: What is this phenomenon?\n'
        f'One voice only. Cite pages like (Page X).\n'
        f'End exactly: "Now — are you ready for the WHY?"\n\nContext:\n{state["context"]}'
    )
    state["what_text"] = what_text
    return (state, screen_what(what_text),
            gr.update(visible=True),
            gr.update(visible=False, value=""),
            gr.update(visible=False),
            gr.update(value="", placeholder="Read above, then press Begin Why Stage…"))


def begin_why(state):
    state["stage"] = "why"
    raw   = rag.chat(
        f'Topic: "{state["question"]}"\nExplanation: "{state["what_text"][:500]}"\n'
        f'Difficulty: {state["difficulty"]}\n'
        f'5 hint phrases (≤9 words) for WHY (purpose/reason/motivation).\n'
        f'easy=direct | medium=indirect | hard=abstract\nReturn ONLY a JSON array of 5 strings.'
    )
    hints = parse_json(raw) or ["Think about the purpose","What problem did this solve?",
        "What would change without it?","What motivated those involved?","Follow cause and effect…"]
    return (state, screen_bubbles(hints, "WHY STAGE — DR. ANCHOR REASONING"),
            gr.update(visible=False),
            gr.update(value="", placeholder="Why did this happen? Write your answer…"))


def submit_answer(answer, state):
    if not answer.strip():
        return state, gr.update(), gr.update(visible=False), gr.update(value="")

    def grade(stage_label):
        raw = rag.chat(
            f'Question: "{state["question"]}"\nStage: {stage_label}\n'
            f'Answer: "{answer}"\nContext: {state["context"][:700]}\n'
            f'Grade 0-10. Return ONLY JSON: {{"grade":7,"feedback":"one sentence"}}'
        )
        return parse_json(raw, key="grade", default=6)

    if state["stage"] == "why":
        state.update(why_answer=answer, why_grade=grade("WHY"), stage="how")
        raw = rag.chat(
            f'Topic: "{state["question"]}"\nExplanation: "{state["what_text"][:500]}"\n'
            f'Difficulty: {state["difficulty"]}\n'
            f'5 hint phrases (≤9 words) for HOW (mechanism/process/sequence).\n'
            f'easy=direct | medium=indirect | hard=abstract\nReturn ONLY a JSON array of 5 strings.'
        )
        hints = parse_json(raw) or ["Follow the sequence","What mechanism enabled this?",
            "Think about the steps","What came first?","Process, not just outcome…"]
        return (state, screen_bubbles(hints, "HOW STAGE — DR. ANCHOR REASONING"),
                gr.update(visible=False),
                gr.update(value="", placeholder="How did this unfold? Describe the process…"))

    elif state["stage"] == "how":
        state.update(how_answer=answer, how_grade=grade("HOW"), stage="results")
        results = rag.chat(
            f'Student completed a full session.\nTopic: "{state["question"]}"\n'
            f'WHY answer: "{state["why_answer"]}" (Grade: {state["why_grade"]}/10)\n'
            f'HOW answer: "{state["how_answer"]}" (Grade: {state["how_grade"]}/10)\n'
            f'Context: {state["context"][:900]}\n\n'
            f'Write in this order:\n'
            f'1. What the WHY actually was (2-3 sentences, cite pages)\n'
            f'2. What the HOW actually was (2-3 sentences, cite pages)\n'
            f'3. Honest feedback on their WHY\n4. Honest feedback on their HOW\n'
            f'5. Both grades on one dramatic line\n'
            f'6. A moving quote tied to this topic and their effort\nMake it count.'
        )
        return (state, screen_results(results),
                gr.update(visible=False),
                gr.update(value="", placeholder="Session complete. Enter new topic above."))

    return state, gr.update(), gr.update(visible=False), gr.update(value="")


# ══════════════════════════════════════════════════
# 7. UI  — layout and wiring only, zero logic
#    Rule: the UI block should contain no if/else, no math,
#    no string building. It only describes layout and
#    connects events to handlers.
# ══════════════════════════════════════════════════
CSS = """
.gradio-container,body{background:#000!important;}
input,textarea{background:#0c0c0c!important;color:#ccc!important;
    border:1px solid #1e1e1e!important;font-family:Georgia,serif!important;}
label{color:#3a3a3a!important;font-family:Georgia,serif!important;}
button{font-family:Georgia,serif!important;letter-spacing:1.5px!important;}
.answer-box textarea{border:1px solid #2a2a2a!important;font-size:15px!important;
    line-height:1.9!important;color:#bbb!important;background:#050505!important;padding:16px!important;}
.answer-box textarea:focus{border-color:#444!important;outline:none!important;}
.answer-box textarea::placeholder{color:#2a2a2a!important;font-style:italic;}
"""

with gr.Blocks(css=CSS, title="Dr. Anchor Reasoning") as demo:
    state          = gr.State(new_state())
    difficulty_val = gr.State("medium")

    gr.Markdown("### ◈ &nbsp; Dr. Anchor Reasoning")

    with gr.Row():
        chat_btn  = gr.Button("💬 Chat Mode",     variant="primary",   scale=1)
        learn_btn = gr.Button("🎮 Learning Mode", variant="secondary", scale=1)

    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
        status    = gr.Textbox(show_label=False, interactive=False, lines=2)

    tutorial = gr.HTML(value="", visible=False)

    with gr.Column(visible=True) as chat_panel:
        chat_display = gr.Chatbot(height=460, label="Chat with Dr. Anchor Reasoning")
        with gr.Row():
            chat_input  = gr.Textbox(placeholder="Ask Dr. Anchor anything…", show_label=False, scale=4)
            chat_submit = gr.Button("Send", variant="primary", scale=1)
        chat_clear = gr.Button("🧹 Clear Chat")

    with gr.Column(visible=False) as learn_panel:
        gr.Markdown("<span style='color:#333;font-size:11px;letter-spacing:2px;'>DIFFICULTY</span>")
        with gr.Row():
            easy_btn   = gr.Button("easy",   variant="secondary", scale=1)
            medium_btn = gr.Button("medium", variant="primary",   scale=1)
            hard_btn   = gr.Button("hard",   variant="secondary", scale=1)
        question_in = gr.Textbox(placeholder="Enter a topic to understand deeply…",
                                 show_label=False, lines=2, visible=False)
        begin_btn   = gr.Button("Begin Learning Session  ◈", variant="primary", visible=False)
        screen      = gr.HTML("")
        why_btn     = gr.Button("◈  Begin Why Stage", variant="primary", visible=False)
        answer_in   = gr.Textbox(placeholder="Your answer will go here…",
                                 show_label=False, lines=4, elem_classes=["answer-box"])
        submit_btn  = gr.Button("Submit Answer  ◈", variant="primary")

    # ── Wiring — read this like a sentence: "when X happens, call Y, update Z"
    chat_btn.click( fn=lambda: switch_mode(True),  outputs=[chat_btn, learn_btn, chat_panel, learn_panel, tutorial])
    learn_btn.click(fn=lambda: switch_mode(False), outputs=[chat_btn, learn_btn, chat_panel, learn_panel, tutorial])

    easy_btn.click(  fn=lambda: set_difficulty("easy"),   outputs=[difficulty_val, easy_btn, medium_btn, hard_btn])
    medium_btn.click(fn=lambda: set_difficulty("medium"), outputs=[difficulty_val, easy_btn, medium_btn, hard_btn])
    hard_btn.click(  fn=lambda: set_difficulty("hard"),   outputs=[difficulty_val, easy_btn, medium_btn, hard_btn])

    pdf_input.change(fn=process_pdf, inputs=pdf_input, outputs=[status, question_in, begin_btn])

    chat_submit.click(fn=chat_respond, inputs=[chat_input, chat_display], outputs=[chat_display, chat_input])
    chat_input.submit(fn=chat_respond, inputs=[chat_input, chat_display], outputs=[chat_display, chat_input])
    chat_clear.click( fn=lambda: [], outputs=chat_display)

    begin_btn.click( fn=begin_what,    inputs=[question_in, difficulty_val, state], outputs=[state, screen, why_btn, question_in, begin_btn, answer_in])
    why_btn.click(   fn=begin_why,     inputs=[state],                              outputs=[state, screen, why_btn, answer_in])
    submit_btn.click(fn=submit_answer, inputs=[answer_in, state],                   outputs=[state, screen, why_btn, answer_in])
    answer_in.submit(fn=submit_answer, inputs=[answer_in, state],                   outputs=[state, screen, why_btn, answer_in])

demo.launch(share=True)