import argparse
import os
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import scrolledtext, ttk
from typing import Any, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

BASE_DIR = Path(__file__).resolve().parent

GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash")
GROQ_MODELS = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")

ROUTING_MODES = (
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
)

_ddg_search = DuckDuckGoSearchResults(
    api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5),
    max_results=5,
    output_format="list",
)


def load_api_keys() -> tuple[str, str]:
    """Load Gemini and Groq API keys from .env or environment variables."""
    load_dotenv(dotenv_path=BASE_DIR / ".env")
    load_dotenv()
    gemini_key = (
        os.getenv("GEMINI_API_KEY") or os.getenv("Gemini_API_Keys") or ""
    ).strip()
    groq_key = (os.getenv("GROQ_API_KEY") or os.getenv("Groq_API_key") or "").strip()
    return gemini_key, groq_key


def extract_text(content: Any) -> str:
    """Normalize string or block-list AIMessage content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


@tool("web_search")
def web_search(query: str) -> str:
    """Search the live web via DuckDuckGo for current news, facts, prices, or URLs."""
    cleaned = (query or "").strip()
    if not cleaned:
        return "Web search error: empty search query."
    try:
        raw_results = _ddg_search.invoke(cleaned)
        if isinstance(raw_results, list):
            if not raw_results:
                return f"No web search results found for: {cleaned}"
            formatted: list[str] = []
            for idx, item in enumerate(raw_results, start=1):
                if isinstance(item, dict):
                    title = str(item.get("title") or "Untitled").strip()
                    link = str(item.get("link") or "").strip()
                    snippet = str(item.get("snippet") or "").strip()
                    formatted.append(
                        f"[{idx}] {title}\nURL: {link}\nSnippet: {snippet}"
                    )
                else:
                    formatted.append(f"[{idx}] {item}")
            return "\n\n".join(formatted)
        text = str(raw_results or "").strip()
        return text or f"No web search results found for: {cleaned}"
    except Exception as exc:
        return f"Web search error ({type(exc).__name__}): {exc}"


@dataclass(frozen=True)
class SearchTraceEntry:
    query: str
    results: str


@dataclass
class AgentResult:
    answer: str
    provider: str
    model: str
    latency_ms: float
    failover_notes: list[str]
    search_traces: list[SearchTraceEntry]


def build_system_prompt() -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    return (
        f"You are a helpful, accurate general-purpose AI assistant. Today's date is {today}.\n"
        "Guidelines:\n"
        "1. For timeless questions (general concepts, programming, math, writing, established "
        "history), answer directly from your knowledge without calling web_search.\n"
        "2. Whenever the user asks about current, live, recent, or time-sensitive information "
        "(news, recent releases, current leaders/versions, live prices, weather, or anything you "
        "are uncertain about), automatically call the `web_search` tool.\n"
        "3. When you use `web_search`, synthesize an accurate answer grounded in the search results "
        "and cite the full https:// source URLs directly in your response (do not use opaque "
        "footnote markers like 【1†L1-L4】).\n"
        "4. If `web_search` returns an error or no results, inform the user clearly instead of "
        "guessing live facts."
    )


def _extract_turn_traces(new_messages: list[Any]) -> list[SearchTraceEntry]:
    """Match AIMessage tool_calls with ToolMessage outputs from the current turn."""
    pending_queries: dict[str, str] = {}
    traces: list[SearchTraceEntry] = []

    for msg in new_messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tc_id = str(tc.get("id") or "")
                args = tc.get("args") or {}
                query = str(args.get("query") or args)
                if tc_id:
                    pending_queries[tc_id] = query
                else:
                    traces.append(SearchTraceEntry(query=query, results=""))
        elif isinstance(msg, ToolMessage):
            tc_id = str(getattr(msg, "tool_call_id", "") or "")
            query = pending_queries.pop(tc_id, str(getattr(msg, "name", "web_search")))
            traces.append(
                SearchTraceEntry(query=query, results=extract_text(msg.content))
            )

    return traces


class SearchAgentRunner:
    """LangChain web-search agent with dual-provider failover and short memory."""

    def __init__(
        self,
        gemini_key: Optional[str] = None,
        groq_key: Optional[str] = None,
        max_history_turns: int = 6,
    ) -> None:
        loaded_gemini, loaded_groq = load_api_keys()
        self.gemini_key = (
            gemini_key if gemini_key is not None else loaded_gemini
        ).strip()
        self.groq_key = (groq_key if groq_key is not None else loaded_groq).strip()
        self.max_history_turns = max_history_turns
        self.history: list[dict[str, str]] = []

    def clear_history(self) -> None:
        self.history.clear()

    def _recent_history(self) -> list[dict[str, str]]:
        return self.history[-(self.max_history_turns * 2) :]

    @staticmethod
    def _build_attempts(mode: str) -> list[tuple[str, str]]:
        gemini_chain = [("Gemini", m) for m in GEMINI_MODELS]
        groq_chain = [("Groq", m) for m in GROQ_MODELS]
        if mode == "Auto (Gemini -> Groq)":
            return gemini_chain + groq_chain
        if mode == "Auto (Groq -> Gemini)":
            return groq_chain + gemini_chain
        if mode == "Gemini Only":
            return gemini_chain
        if mode == "Groq Only":
            return groq_chain
        raise ValueError(f"Unsupported routing mode: {mode}")

    def _build_chat_model(self, provider: str, model_id: str) -> Any:
        if provider == "Gemini":
            if not self.gemini_key:
                raise RuntimeError(
                    "GEMINI_API_KEY (or Gemini_API_Keys) is missing in .env."
                )
            return ChatGoogleGenerativeAI(
                model=model_id,
                google_api_key=self.gemini_key,
                max_output_tokens=1024,
                timeout=15,
                max_retries=0,
            )
        if not self.groq_key:
            raise RuntimeError("GROQ_API_KEY (or Groq_API_key) is missing in .env.")
        return ChatGroq(
            model=model_id,
            groq_api_key=self.groq_key,
            temperature=0.2,
            max_tokens=1024,
            request_timeout=25,
            max_retries=0,
        )

    def ask(self, question: str, mode: str = ROUTING_MODES[0]) -> AgentResult:
        attempts = self._build_attempts(mode)
        failover_notes: list[str] = []
        messages_in = [*self._recent_history(), {"role": "user", "content": question}]
        system_prompt = build_system_prompt()
        start_total = time.perf_counter()

        for provider, model_id in attempts:
            try:
                chat_model = self._build_chat_model(provider, model_id)
                agent = create_agent(
                    model=chat_model,
                    tools=[web_search],
                    system_prompt=system_prompt,
                )
                response = agent.invoke({"messages": messages_in})
                all_messages = response.get("messages", [])
                new_messages = all_messages[len(messages_in) :]
                search_traces = _extract_turn_traces(new_messages)

                answer = ""
                for msg in reversed(new_messages or all_messages):
                    if isinstance(msg, AIMessage):
                        answer = extract_text(msg.content)
                        if answer:
                            break
                if not answer:
                    raise RuntimeError(
                        f"{provider} model '{model_id}' returned an empty response."
                    )

                latency_ms = (time.perf_counter() - start_total) * 1000.0
                self.history.append({"role": "user", "content": question})
                self.history.append({"role": "assistant", "content": answer})
                if len(self.history) > self.max_history_turns * 2:
                    self.history = self.history[-(self.max_history_turns * 2) :]

                return AgentResult(
                    answer=answer,
                    provider=provider,
                    model=model_id,
                    latency_ms=latency_ms,
                    failover_notes=failover_notes,
                    search_traces=search_traces,
                )
            except Exception as exc:
                short_err = str(exc).splitlines()[0][:140]
                failover_notes.append(
                    f"{provider}/{model_id} failed ({type(exc).__name__}: {short_err})"
                )

        raise RuntimeError(
            "All configured models failed:\n- " + "\n- ".join(failover_notes)
        )


def format_traces_text(traces: list[SearchTraceEntry]) -> str:
    if not traces:
        return "Direct answer (web_search was not called for this turn)."
    blocks: list[str] = []
    for idx, entry in enumerate(traces, start=1):
        blocks.append(f"=== Query {idx}: {entry.query} ===\n{entry.results}")
    return "\n\n".join(blocks)


class SearchAgentGUI:
    """Tkinter GUI for the LangChain Web Search Agent."""

    def __init__(self, root: tk.Tk, runner: SearchAgentRunner) -> None:
        self.root = root
        self.runner = runner
        self.is_running = False
        self.trace_pane_visible = True

        self.root.title("LangChain Web Search Agent (Gemini / Groq)")
        self.root.geometry("1040x680")
        self.root.minsize(780, 520)

        self._build_ui()
        self._append_greeting()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # Top toolbar
        toolbar = ttk.Frame(outer)
        toolbar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(toolbar, text="Routing:").pack(side=tk.LEFT, padx=(0, 6))
        self.mode_var = tk.StringVar(value=ROUTING_MODES[0])
        self.mode_combo = ttk.Combobox(
            toolbar,
            textvariable=self.mode_var,
            values=ROUTING_MODES,
            state="readonly",
            width=24,
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(0, 12))

        self.show_trace_var = tk.BooleanVar(value=True)
        self.show_trace_chk = ttk.Checkbutton(
            toolbar,
            text="Show Search Trace",
            variable=self.show_trace_var,
            command=self._toggle_trace_pane,
        )
        self.show_trace_chk.pack(side=tk.LEFT, padx=(0, 12))

        self.clear_btn = ttk.Button(toolbar, text="Clear Chat", command=self.on_clear)
        self.clear_btn.pack(side=tk.LEFT)

        g_status = "OK" if self.runner.gemini_key else "Missing"
        q_status = "OK" if self.runner.groq_key else "Missing"
        keys_ok = bool(self.runner.gemini_key and self.runner.groq_key)
        key_color = "#15803d" if keys_ok else "#b45309"
        tk.Label(
            toolbar,
            text=f"Keys: Gemini={g_status} | Groq={q_status}",
            fg=key_color,
        ).pack(side=tk.RIGHT)

        # Split pane (Chat left, Search Trace right)
        self.paned = ttk.PanedWindow(outer, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True)

        chat_frame = ttk.Frame(self.paned, padding=(0, 0, 6, 0))
        self.paned.add(chat_frame, weight=3)

        ttk.Label(chat_frame, text="Conversation:").pack(anchor=tk.W)
        self.chat_text = scrolledtext.ScrolledText(
            chat_frame, wrap=tk.WORD, font=("Segoe UI", 10), state=tk.DISABLED
        )
        self.chat_text.pack(fill=tk.BOTH, expand=True, pady=(4, 8))
        self.chat_text.tag_configure(
            "user_label", foreground="#1d4ed8", font=("Segoe UI", 10, "bold")
        )
        self.chat_text.tag_configure(
            "bot_label", foreground="#15803d", font=("Segoe UI", 10, "bold")
        )
        self.chat_text.tag_configure(
            "meta", foreground="#4b5563", font=("Segoe UI", 9, "italic")
        )
        self.chat_text.tag_configure("error", foreground="#b91c1c")

        input_row = ttk.Frame(chat_frame)
        input_row.pack(fill=tk.X)

        self.input_text = tk.Text(
            input_row, height=3, wrap=tk.WORD, font=("Segoe UI", 10)
        )
        self.input_text.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.input_text.bind("<Return>", self._on_enter_pressed)

        self.send_btn = ttk.Button(
            input_row, text="Send", command=self.on_send, width=12
        )
        self.send_btn.pack(side=tk.RIGHT, fill=tk.Y)

        self.trace_frame = ttk.Frame(self.paned, padding=(6, 0, 0, 0))
        self.paned.add(self.trace_frame, weight=2)

        ttk.Label(
            self.trace_frame, text="Search Trace (Queries & DuckDuckGo Results):"
        ).pack(anchor=tk.W)
        self.trace_text = scrolledtext.ScrolledText(
            self.trace_frame, wrap=tk.WORD, font=("Consolas", 9), state=tk.DISABLED
        )
        self.trace_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.trace_text.tag_configure(
            "query_header", foreground="#0f766e", font=("Consolas", 9, "bold")
        )

        # Bottom status bar
        status_bar = ttk.Frame(outer)
        status_bar.pack(fill=tk.X, pady=(8, 0))
        self.status_var = tk.StringVar(
            value="Ready | Ask timeless questions directly or live questions for web search"
        )
        self.latency_var = tk.StringVar(value="Latency: —")
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Label(status_bar, textvariable=self.latency_var).pack(side=tk.RIGHT)

    def _append_greeting(self) -> None:
        self._append_chat(
            "Search Agent",
            "Hello! Ask any general question (answered directly) or any current/live question "
            "(I will automatically search DuckDuckGo and cite source URLs).",
            tag="bot_label",
        )

    def _toggle_trace_pane(self) -> None:
        show = self.show_trace_var.get()
        if show and not self.trace_pane_visible:
            self.paned.add(self.trace_frame, weight=2)
            self.trace_pane_visible = True
        elif not show and self.trace_pane_visible:
            self.paned.forget(self.trace_frame)
            self.trace_pane_visible = False

    def _append_chat(
        self, speaker: str, message: str, tag: str = "bot_label", meta: str = ""
    ) -> None:
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.insert(tk.END, f"{speaker}:\n", tag)
        self.chat_text.insert(tk.END, f"{message}\n")
        if meta:
            self.chat_text.insert(tk.END, f"[{meta}]\n", "meta")
        self.chat_text.insert(tk.END, "\n")
        self.chat_text.see(tk.END)
        self.chat_text.config(state=tk.DISABLED)

    def _append_error(self, message: str) -> None:
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.insert(tk.END, f"Error: {message}\n\n", "error")
        self.chat_text.see(tk.END)
        self.chat_text.config(state=tk.DISABLED)

    def _update_trace_panel(self, traces: list[SearchTraceEntry]) -> None:
        self.trace_text.config(state=tk.NORMAL)
        self.trace_text.delete("1.0", tk.END)
        if not traces:
            self.trace_text.insert(
                tk.END, "Direct answer — web_search tool was not called for this turn."
            )
        else:
            for idx, entry in enumerate(traces, start=1):
                self.trace_text.insert(
                    tk.END, f"=== Query {idx}: {entry.query} ===\n", "query_header"
                )
                self.trace_text.insert(tk.END, f"{entry.results}\n\n")
        self.trace_text.config(state=tk.DISABLED)

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        self.send_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.clear_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.mode_combo.config(state=tk.DISABLED if busy else "readonly")

    def _on_enter_pressed(self, event: tk.Event) -> Optional[str]:
        if event.state & 0x1:
            return None
        self.on_send()
        return "break"

    def on_clear(self) -> None:
        if self.is_running:
            return
        self.runner.clear_history()
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.config(state=tk.DISABLED)
        self.trace_text.config(state=tk.NORMAL)
        self.trace_text.delete("1.0", tk.END)
        self.trace_text.config(state=tk.DISABLED)
        self.status_var.set("Chat cleared")
        self.latency_var.set("Latency: —")
        self._append_greeting()

    def on_send(self) -> None:
        if self.is_running:
            return
        question = self.input_text.get("1.0", tk.END).strip()
        if not question:
            return
        self.input_text.delete("1.0", tk.END)
        self._append_chat("You", question, tag="user_label")

        mode = self.mode_var.get()
        self._set_busy(True)
        self.status_var.set(f"Running agent ({mode})...")
        self.latency_var.set("Latency: ...")

        worker = threading.Thread(
            target=self._run_query, args=(question, mode), daemon=True
        )
        worker.start()

    def _run_query(self, question: str, mode: str) -> None:
        try:
            result = self.runner.ask(question, mode=mode)
            self.root.after(0, self._handle_success, result)
        except Exception as exc:
            self.root.after(0, self._handle_error, str(exc))

    def _handle_success(self, result: AgentResult) -> None:
        search_count = len(result.search_traces)
        search_status = (
            f"Web Search ({search_count} {'query' if search_count == 1 else 'queries'})"
            if search_count
            else "Direct (no search)"
        )
        failover_info = (
            f" | Failover: {len(result.failover_notes)} fallback(s)"
            if result.failover_notes
            else ""
        )
        meta = (
            f"{result.provider} ({result.model}) | {search_status} | "
            f"{result.latency_ms:.0f} ms{failover_info}"
        )
        self._append_chat("Search Agent", result.answer, tag="bot_label", meta=meta)
        self._update_trace_panel(result.search_traces)
        self.status_var.set(
            f"Provider: {result.provider} ({result.model}) | {search_status}{failover_info}"
        )
        self.latency_var.set(
            f"Latency: {result.latency_ms:.0f} ms ({result.latency_ms / 1000:.2f} s)"
        )
        self._set_busy(False)

    def _handle_error(self, error_msg: str) -> None:
        self._append_error(error_msg)
        self.status_var.set("Error: All configured providers failed")
        self.latency_var.set("Latency: —")
        self._set_busy(False)


def run_cli(runner: SearchAgentRunner) -> None:
    """Interactive terminal mode for the LangChain web search agent."""
    mode = ROUTING_MODES[0]
    show_trace = False

    print("LangChain Web Search Agent (CLI Mode)")
    print("Commands: /mode <1-4>, /trace, /clear, /quit")
    print("Modes: 1=Auto(Gemini->Groq) 2=Auto(Groq->Gemini) 3=Gemini Only 4=Groq Only\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "/clear":
            runner.clear_history()
            print("[Conversation memory cleared]\n")
            continue
        if user_input.lower() == "/trace":
            show_trace = not show_trace
            print(f"[Search trace display: {'ON' if show_trace else 'OFF'}]\n")
            continue
        if user_input.lower().startswith("/mode"):
            parts = user_input.split(maxsplit=1)
            if len(parts) == 2 and parts[1] in {"1", "2", "3", "4"}:
                mode = ROUTING_MODES[int(parts[1]) - 1]
                print(f"[Routing mode set to: {mode}]\n")
            else:
                print("[Usage: /mode 1|2|3|4]\n")
            continue

        try:
            result = runner.ask(user_input, mode=mode)
            search_status = (
                f"Web Search ({len(result.search_traces)})"
                if result.search_traces
                else "Direct (no search)"
            )
            print(
                f"\nAssistant ({result.provider} / {result.model} | {search_status} | {result.latency_ms:.0f} ms):"
            )
            print(result.answer)
            if result.failover_notes:
                print("Failover notes:", " ; ".join(result.failover_notes))
            if show_trace:
                print("\n--- Search Trace ---")
                print(format_traces_text(result.search_traces))
                print("--------------------")
            print()
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="General-Purpose LangChain Web Search Agent (Tkinter GUI or --cli)"
    )
    parser.add_argument(
        "--cli", action="store_true", help="Run in interactive terminal mode."
    )
    args = parser.parse_args()

    runner = SearchAgentRunner()

    if args.cli:
        run_cli(runner)
    else:
        root = tk.Tk()
        SearchAgentGUI(root, runner)
        root.mainloop()


if __name__ == "__main__":
    main()
