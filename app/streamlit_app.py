"""Streamlit demo: fleet risk, per-engine explanation, and the agent with
human approval of maintenance tickets.

  streamlit run app/streamlit_app.py
"""

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pdm.agent.graph import build_graph, load_env, make_llm, run  # noqa: E402
from pdm.agent.tools import make_tools  # noqa: E402
from pdm.data import DATA_DIR  # noqa: E402
from pdm.explain import CAVEAT, sensor_contributions  # noqa: E402
from pdm.features import last_cycle, rolling_features  # noqa: E402
from pdm.fleet import Fleet  # noqa: E402
from pdm.manual import load_manual  # noqa: E402
from pdm.model import load  # noqa: E402
from pdm.tickets import TicketStore, priority_for  # noqa: E402

BLUE, RED, GRAY, TEXT_2, GRID = "#257de0", "#ec4647", "#b8b8b8", "#666666", "#e6e6e6"
SESSION_LIMIT = int(os.getenv("DEMO_SESSION_LIMIT", "5"))

st.set_page_config(page_title="Turbofan maintenance copilot", page_icon="🛠️", layout="wide")

# Streamlit Cloud keeps secrets in st.secrets; the code reads the environment.
try:
    for k, v in st.secrets.items():
        os.environ.setdefault(k, str(v))
except Exception:
    pass
load_env()


@st.cache_resource
def resources():
    if not (DATA_DIR / "test_FD001.txt").exists():
        import subprocess

        subprocess.run([str(ROOT / "scripts" / "download_data.sh")], check=True)
    model = load()
    return model, Fleet.from_test_set(model), load_manual()


model, fleet, manual = resources()

if "thread" not in st.session_state:
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.chat = []
    st.session_state.pending = None
    st.session_state.questions = 0
    # Tickets live per visitor in a temp file, so demo visitors never share or keep them
    st.session_state.store = TicketStore(Path(tempfile.mkdtemp()) / "tickets.json")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


# ---------------------------------------------------------------- header
st.title("Turbofan maintenance copilot")
st.caption(
    "Remaining-life predictions for 100 simulated jet engines (NASA C-MAPSS FD001), explained per sensor with "
    "SHAP, and an agent that checks the maintenance manual and drafts tickets **you** approve. "
    "[Code and evaluation](https://github.com/salamon30/predictive-maintenance)"
)

# ---------------------------------------------------------------- fleet
left, right = st.columns([1, 2.2], gap="large")
with left:
    st.subheader("Engines most at risk")
    risk = fleet.at_risk(10)
    st.dataframe(
        [{"Engine": r["unit"], "Predicted RUL": r["predicted_rul_cycles"],
          "Priority": priority_for(r["predicted_rul_cycles"]), "Cycles run": r["cycles_run"]} for r in risk],
        hide_index=True, width="stretch",
    )
    unit = st.selectbox("Engine", fleet.units, index=fleet.units.index(risk[0]["unit"]))

status = fleet.status(unit)
history = fleet.history(unit)

with right:
    st.subheader(f"Engine {unit}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted remaining life", f"{status['predicted_rul_cycles']:.0f} cycles")
    c2.metric("Priority", priority_for(status["predicted_rul_cycles"]).capitalize())
    c3.metric("Cycles run so far", status["cycles_run"])

    x = last_cycle(history, rolling_features(history))
    contrib, base = sensor_contributions(model, x)
    row = contrib.iloc[0].rename({"cycle": "engine age"})
    shown = row.reindex(row.abs().sort_values(ascending=False).index[:8]).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.barh(shown.index, shown.values, color=[RED if v < 0 else BLUE for v in shown.values], height=0.6)
    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("effect on predicted remaining life (cycles)", color=TEXT_2, fontsize=9)
    ax.set_title(f"From the fleet average of {base:.0f} cycles to {status['predicted_rul_cycles']:.0f}: "
                 "red lowers it, blue raises it", loc="left", fontsize=9.5, color=TEXT_2)
    _style(ax)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(CAVEAT)

    drivers = status["top_sensors_lowering_rul"]
    if drivers:
        top = drivers[0]["sensor"]
        h = model.healthy[top]
        fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150)
        ax.axhspan(h["mean"] - 2 * h["std"], h["mean"] + 2 * h["std"], color="#efefef", label="healthy range (±2 sd)")
        ax.plot(history["cycle"], history[top], color=GRAY, linewidth=0.8, label="reading")
        ax.plot(history["cycle"], history[top].rolling(5, min_periods=1).mean(), color=BLUE, linewidth=2,
                label="5-cycle mean")
        ax.set_xlabel("cycle", color=TEXT_2, fontsize=9)
        ax.set_title(f"{top}: {drivers[0]['description']} ({drivers[0]['unit']})", loc="left", fontsize=9.5,
                     color="#191919")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        _style(ax)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------------------------------------------------------- agent
st.divider()
st.subheader("Ask the maintenance agent")
has_key = bool(os.getenv("NVIDIA_API_KEY") or os.getenv("LLM_API_KEY"))
if not has_key:
    st.info("The agent needs an LLM API key (NVIDIA_API_KEY). Everything above works without it.")
else:
    if "graph" not in st.session_state:
        tools = make_tools(fleet, manual, st.session_state.store)
        st.session_state.graph = build_graph(make_llm(), tools)

    for role, text in st.session_state.chat:
        st.chat_message(role).markdown(text)

    def _decide(approved: bool, note: str):
        out = run(st.session_state.graph, st.session_state.thread, resume={"approved": approved, "note": note})
        _after(out)

    def _after(out):
        st.session_state.pending = out["pending_approval"]
        if not out["pending_approval"]:
            st.session_state.chat.append(("assistant", str(out["messages"][-1].content)))

    if st.session_state.pending:
        draft = st.session_state.pending["draft"]
        with st.container(border=True):
            st.markdown(f"**Ticket awaiting your approval** · engine {draft['unit']} · "
                        f"priority **{draft['priority']}**")
            st.markdown(draft["summary"])
            st.markdown("\n".join(f"- {a}" for a in draft["actions"]))
            st.caption("Manual pages: " + ", ".join(f"FAA-H-8083-32B p. {p}" for p in draft["manual_pages"]))
            note = st.text_input("Note (optional)")
            a, r = st.columns(2)
            if a.button("Approve and create ticket", type="primary", width="stretch"):
                with st.spinner("Creating the ticket..."):
                    _decide(True, note)
                st.rerun()
            if r.button("Reject", width="stretch"):
                with st.spinner("..."):
                    _decide(False, note)
                st.rerun()
    elif st.session_state.questions >= SESSION_LIMIT:
        st.warning(f"This demo allows {SESSION_LIMIT} questions per visit.")
    else:
        prompt = st.chat_input(f"e.g. 'What should we do about engine {unit}?' or 'Which engines need attention?'")
        if prompt:
            st.session_state.questions += 1
            st.session_state.chat.append(("user", prompt))
            with st.spinner("Checking the engine, the manual and drafting a plan (about 30 s)..."):
                try:
                    _after(run(st.session_state.graph, st.session_state.thread, prompt))
                except Exception as e:  # keep the page alive if the LLM API fails
                    st.session_state.chat.append(("assistant", f"The LLM call failed: {e}"))
            st.rerun()

    tickets = st.session_state.store.all()
    if tickets:
        st.markdown("**Tickets created in this session**")
        st.code(json.dumps(tickets, indent=2), language="json")

# ---------------------------------------------------------------- manual
with st.expander("Search the maintenance manual directly (no LLM)"):
    q = st.text_input("Query", "high exhaust gas temperature")
    for p in manual.search(q):
        st.markdown(f"**{p.citation()}** · score {p.score}")
        st.caption(p.text[:600] + ("…" if len(p.text) > 600 else ""))
