# ToolBench — Multi-Tool LangChain Agent (Groq + Streamlit)

A chat interface where an LLM agent (running on Groq via LangChain + LangGraph) can
call multiple tools — math, weather, time, word count, and live web search — and you
can watch every tool call happen in a live "trace" console under each reply.

## Project structure

```
toolbench/
├── app.py                 # Streamlit UI + agent logic
├── tools.py                # All LangChain tool definitions
├── requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml         # Theme config
└── README.md
```

## 1. Run locally

```bash
# clone / unzip the project, then:
cd toolbench
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# edit .env and paste your Groq key from console.groq.com

streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

You can also skip `.env` entirely and just paste your Groq API key directly into the
sidebar field in the app — it's only kept in memory for that session.

## 2. Deploy on Streamlit Community Cloud (free)

1. Push this project to a **public or private GitHub repo**.
2. Go to **share.streamlit.io** and sign in with GitHub.
3. Click **"New app"** → select your repo, branch, and set the main file path to `app.py`.
4. Before deploying, click **"Advanced settings" → "Secrets"** and add:
   ```toml
   GROQ_API_KEY = "your-groq-api-key-here"
   ```
   (This lets the app read the key via `os.environ.get("GROQ_API_KEY")` as a default,
   so users don't have to paste a key at all if you want it pre-configured. If you'd
   rather each visitor use their *own* key, just leave this blank — the sidebar field
   handles that.)
5. Click **Deploy**. Streamlit Cloud will install `requirements.txt` and launch the app.
6. Your app will be live at a URL like:
   `https://your-app-name.streamlit.app`

### Notes for deployment
- `duckduckgo-search` (the web-search tool) needs outbound internet access, which
  Streamlit Cloud allows by default.
- No GPU or special hardware needed — Groq handles all inference remotely.
- Free tier apps sleep after inactivity; the first request after sleeping takes a
  few seconds longer to "wake up."

## 3. Customizing tools

Add a new tool in `tools.py`:

```python
@tool
def your_tool(arg: str) -> str:
    """One-line description the LLM uses to decide when to call this."""
    return "result"
```

Then add it to the `TOOL_REGISTRY` dict under the relevant category (or a new one) —
it will automatically show up as a toggle in the sidebar.

## 4. How the trace works

After the agent responds, the app walks through the full LangGraph message list,
matches each `ToolMessage` back to the `AIMessage.tool_calls` that requested it, and
renders each as a line in the monospace "trace console" beneath the reply — so you can
see exactly which tools fired, with what arguments, and what they returned.
