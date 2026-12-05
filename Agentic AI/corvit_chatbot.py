import argparse
import math
import os
import re
import threading
import time
import tkinter as tk
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tkinter import scrolledtext, ttk
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_PATH = BASE_DIR / "assets" / "corvit.txt"

GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash")
GROQ_MODELS = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")

ROUTING_MODES = (
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
)

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./+-][a-z0-9]+)*")


def load_api_keys() -> tuple[str, str]:
    """Load Gemini and Groq API keys from .env or environment variables."""
    load_dotenv(dotenv_path=BASE_DIR / ".env")
    load_dotenv()
    gemini_key = (
        os.getenv("GEMINI_API_KEY") or os.getenv("Gemini_API_Keys") or ""
    ).strip()
    groq_key = (os.getenv("GROQ_API_KEY") or os.getenv("Groq_API_key") or "").strip()
    return gemini_key, groq_key


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lowercase terms, dropping common stopwords."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        tokens.append(raw)
        # Also index sub-parts for hyphen/slash terms like "200-301" or "ccna/ccnp"
        if any(sep in raw for sep in ("-", "/", ".")):
            for part in re.split(r"[-/.]", raw):
                if part and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    section: str
    title: str
    content: str

    @property
    def full_text(self) -> str:
        header = f"{self.section} > {self.title}" if self.title else self.section
        return f"[{header}]\n{self.content}"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class RAGRetriever:
    """Pure-Python section chunker and BM25 + keyword retriever."""

    def __init__(
        self,
        source_path: Path = KNOWLEDGE_PATH,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.source_path = Path(source_path)
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._doc_freqs: list[Counter[str]] = []
        self._header_tokens: list[set[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        """Load the knowledge file, chunk by sections, and build the BM25 index."""
        raw_text = self.source_path.read_text(encoding="utf-8")
        self.chunks = self._parse_sections(raw_text)
        self._build_index()

    @staticmethod
    def _parse_sections(raw_text: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_section = "General Information"
        current_title = ""
        buffer: list[str] = []
        idx = 1

        def flush() -> None:
            nonlocal idx
            body = "\n".join(buffer).strip()
            if not body:
                return
            chunks.append(
                Chunk(
                    chunk_id=f"S{idx}",
                    section=current_section,
                    title=current_title or current_section,
                    content=body,
                )
            )
            idx += 1

        for line in raw_text.splitlines():
            stripped = line.strip()
            if set(stripped) == {"="} and len(stripped) >= 10:
                continue
            if stripped.startswith("## "):
                flush()
                buffer.clear()
                current_section = stripped[3:].strip()
                current_title = ""
                continue
            if stripped.startswith("### "):
                flush()
                buffer.clear()
                current_title = stripped[4:].strip()
                continue
            if stripped.startswith("# ") and not chunks and not buffer:
                continue
            buffer.append(line)

        flush()
        return chunks

    def _build_index(self) -> None:
        self._doc_freqs = []
        self._header_tokens = []
        self._doc_lens = []
        df_counts: Counter[str] = Counter()

        for chunk in self.chunks:
            doc_tokens = tokenize(chunk.full_text)
            tf = Counter(doc_tokens)
            self._doc_freqs.append(tf)
            self._header_tokens.append(
                set(tokenize(f"{chunk.section} {chunk.title}"))
            )
            self._doc_lens.append(len(doc_tokens))
            for term in tf:
                df_counts[term] += 1

        num_docs = len(self.chunks)
        self._avg_dl = (sum(self._doc_lens) / num_docs) if num_docs else 1.0
        self._idf = {
            term: math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the top-k highest scoring chunks for the user query."""
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        unique_query_terms = list(dict.fromkeys(query_tokens))
        normalized_query = " ".join(query_tokens)
        scored: list[RetrievedChunk] = []

        for idx, chunk in enumerate(self.chunks):
            tf_map = self._doc_freqs[idx]
            dl = self._doc_lens[idx] or 1
            bm25 = 0.0
            header_hits = 0

            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf > 0:
                    idf = self._idf.get(term, 0.0)
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                    bm25 += idf * ((tf * (self.k1 + 1.0)) / denom)
                if term in self._header_tokens[idx]:
                    header_hits += 1

            if bm25 <= 0.0:
                continue

            # Boost exact multi-word phrase or section-header matches
            header_boost = 1.25 * header_hits
            phrase_boost = (
                1.0
                if len(unique_query_terms) > 1
                and normalized_query in chunk.full_text.lower()
                else 0.0
            )
            total_score = bm25 + header_boost + phrase_boost
            scored.append(RetrievedChunk(chunk=chunk, score=total_score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


@dataclass
class LLMResult:
    answer: str
    provider: str
    model: str
    latency_ms: float
    failover_notes: list[str]
    retrieved: list[RetrievedChunk]


def build_system_prompt() -> str:
    return (
        "You are the official virtual admissions and student-support assistant for "
        "Corvit Systems Rawalpindi.\n"
        "Rules you MUST follow:\n"
        "1. Answer strictly using ONLY the retrieved knowledge-base context provided below "
        "and relevant conversation history.\n"
        "2. Do NOT invent course fees, durations, schedules, instructor names, or policies "
        "that are not in the retrieved context.\n"
        "3. Whenever your answer includes details tagged [SAMPLE DATA] (such as illustrative "
        "PKR fees, durations, weekly timings, sample trainers, lab capacities, or sample "
        "policies), explicitly note that those details are sample/indicative data and advise "
        "confirming live batch details with the campus.\n"
        "4. If the retrieved context does not contain the answer, politely say so and share "
        "Corvit Systems Rawalpindi's official contact details:\n"
        "   - Address: 2nd Floor, Zawar Center, Near 6th Road Bridge (Opposite Rabi Center), "
        "Main Murree Road, Satellite Town, Rawalpindi\n"
        "   - Phone: 051-4928004 / 051-4928005\n"
        "   - WhatsApp: +92 311 1444473\n"
        "   - Email: rwp@corvit.com\n"
        "5. Keep responses concise, helpful, and easy to read."
    )


def format_context_block(retrieved: list[RetrievedChunk]) -> str:
    if not retrieved:
        return "No matching sections found in the Corvit Rawalpindi knowledge base."
    parts = [
        f"[{item.chunk.chunk_id} | score={item.score:.2f}] {item.chunk.full_text}"
        for item in retrieved
    ]
    return "\n\n---\n\n".join(parts)


class AutoSwitchLLM:
    """Dual-API LLM client with automatic provider/model failover and short memory."""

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

    def _build_attempts(self, mode: str) -> list[tuple[str, str]]:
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

    def _call_gemini(
        self, model: str, system_prompt: str, user_prompt: str
    ) -> str:
        if not self.gemini_key:
            raise RuntimeError("GEMINI_API_KEY (or Gemini_API_Keys) is missing in .env.")
        client = genai.Client(
            api_key=self.gemini_key,
            http_options=genai_types.HttpOptions(
                timeout=20000,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )
        contents: list[genai_types.Content] = []
        for msg in self._recent_history():
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=role, parts=[genai_types.Part.from_text(text=msg["content"])]
                )
            )
        contents.append(
            genai_types.Content(
                role="user", parts=[genai_types.Part.from_text(text=user_prompt)]
            )
        )
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
                max_output_tokens=768,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError(f"Gemini model '{model}' returned an empty response.")
        return text

    def _call_groq(self, model: str, system_prompt: str, user_prompt: str) -> str:
        if not self.groq_key:
            raise RuntimeError("GROQ_API_KEY (or Groq_API_key) is missing in .env.")
        client = Groq(api_key=self.groq_key, timeout=20.0, max_retries=0)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self._recent_history())
        messages.append({"role": "user", "content": user_prompt})
        completion = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.2,
            max_tokens=768,
        )
        text = ""
        if completion.choices:
            text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"Groq model '{model}' returned an empty response.")
        return text

    def ask(
        self,
        question: str,
        retriever: RAGRetriever,
        mode: str = ROUTING_MODES[0],
        top_k: int = 4,
    ) -> LLMResult:
        retrieved = retriever.retrieve(question, top_k=top_k)
        context_block = format_context_block(retrieved)
        system_prompt = build_system_prompt()
        augmented_prompt = (
            f"Retrieved Knowledge Base Context:\n{context_block}\n\n"
            f"Student Question:\n{question}"
        )

        attempts = self._build_attempts(mode)
        failover_notes: list[str] = []
        start_total = time.perf_counter()

        for provider, model in attempts:
            try:
                if provider == "Gemini":
                    answer = self._call_gemini(model, system_prompt, augmented_prompt)
                else:
                    answer = self._call_groq(model, system_prompt, augmented_prompt)
                latency_ms = (time.perf_counter() - start_total) * 1000.0
                self.history.append({"role": "user", "content": question})
                self.history.append({"role": "assistant", "content": answer})
                if len(self.history) > self.max_history_turns * 2:
                    self.history = self.history[-(self.max_history_turns * 2) :]
                return LLMResult(
                    answer=answer,
                    provider=provider,
                    model=model,
                    latency_ms=latency_ms,
                    failover_notes=failover_notes,
                    retrieved=retrieved,
                )
            except Exception as exc:
                short_err = str(exc).splitlines()[0][:140]
                failover_notes.append(
                    f"{provider}/{model} failed ({type(exc).__name__}: {short_err})"
                )

        raise RuntimeError(
            "All configured models failed:\n- " + "\n- ".join(failover_notes)
        )


class CorvitChatbotGUI:
    """Tkinter GUI for the Corvit Systems Rawalpindi RAG Chatbot."""

    def __init__(
        self,
        root: tk.Tk,
        retriever: RAGRetriever,
        llm: AutoSwitchLLM,
    ) -> None:
        self.root = root
        self.retriever = retriever
        self.llm = llm
        self.is_running = False
        self.rag_pane_visible = True

        self.root.title("Corvit Systems Rawalpindi — RAG Assistant")
        self.root.geometry("1040x680")
        self.root.minsize(780, 520)

        self._build_ui()
        self._append_system_greeting()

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

        self.show_rag_var = tk.BooleanVar(value=True)
        self.show_rag_chk = ttk.Checkbutton(
            toolbar,
            text="Show RAG Context",
            variable=self.show_rag_var,
            command=self._toggle_rag_pane,
        )
        self.show_rag_chk.pack(side=tk.LEFT, padx=(0, 12))

        self.clear_btn = ttk.Button(toolbar, text="Clear Chat", command=self.on_clear)
        self.clear_btn.pack(side=tk.LEFT)

        g_status = "OK" if self.llm.gemini_key else "Missing"
        q_status = "OK" if self.llm.groq_key else "Missing"
        keys_ok = bool(self.llm.gemini_key and self.llm.groq_key)
        key_color = "#15803d" if keys_ok else "#b45309"
        tk.Label(
            toolbar,
            text=f"Keys: Gemini={g_status} | Groq={q_status}",
            fg=key_color,
        ).pack(side=tk.RIGHT)

        # Main split pane (Chat on left, RAG Inspector on right)
        self.paned = ttk.PanedWindow(outer, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True)

        # Left pane: chat + input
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

        # Right pane: RAG Context Inspector
        self.rag_frame = ttk.Frame(self.paned, padding=(6, 0, 0, 0))
        self.paned.add(self.rag_frame, weight=2)

        ttk.Label(self.rag_frame, text="RAG Context Inspector (Retrieved Chunks):").pack(
            anchor=tk.W
        )
        self.rag_text = scrolledtext.ScrolledText(
            self.rag_frame, wrap=tk.WORD, font=("Consolas", 9), state=tk.DISABLED
        )
        self.rag_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.rag_text.tag_configure(
            "chunk_header", foreground="#0f766e", font=("Consolas", 9, "bold")
        )

        # Bottom status bar
        status_bar = ttk.Frame(outer)
        status_bar.pack(fill=tk.X, pady=(8, 0))
        self.status_var = tk.StringVar(
            value=f"Ready | Indexed {len(self.retriever.chunks)} sections from assets/corvit.txt"
        )
        self.latency_var = tk.StringVar(value="Latency: —")
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Label(status_bar, textvariable=self.latency_var).pack(side=tk.RIGHT)

    def _append_system_greeting(self) -> None:
        self._append_chat(
            "Corvit Assistant",
            "Assalam-o-Alaikum! Ask me anything about Corvit Systems Rawalpindi "
            "(courses, fees, trainers, timetable, labs, admission/refund policies, or contact details).",
            tag="bot_label",
        )

    def _toggle_rag_pane(self) -> None:
        show = self.show_rag_var.get()
        if show and not self.rag_pane_visible:
            self.paned.add(self.rag_frame, weight=2)
            self.rag_pane_visible = True
        elif not show and self.rag_pane_visible:
            self.paned.forget(self.rag_frame)
            self.rag_pane_visible = False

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

    def _update_rag_inspector(self, retrieved: list[RetrievedChunk]) -> None:
        self.rag_text.config(state=tk.NORMAL)
        self.rag_text.delete("1.0", tk.END)
        if not retrieved:
            self.rag_text.insert(
                tk.END, "No matching knowledge-base chunks retrieved for this query."
            )
        else:
            for item in retrieved:
                header = (
                    f"=== {item.chunk.chunk_id} | score={item.score:.2f} | "
                    f"{item.chunk.section} > {item.chunk.title} ===\n"
                )
                self.rag_text.insert(tk.END, header, "chunk_header")
                self.rag_text.insert(tk.END, f"{item.chunk.content}\n\n")
        self.rag_text.config(state=tk.DISABLED)

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        self.send_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.clear_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.mode_combo.config(state=tk.DISABLED if busy else "readonly")

    def _on_enter_pressed(self, event: tk.Event) -> Optional[str]:
        if event.state & 0x1:  # Shift+Enter inserts newline
            return None
        self.on_send()
        return "break"

    def on_clear(self) -> None:
        if self.is_running:
            return
        self.llm.clear_history()
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.config(state=tk.DISABLED)
        self.rag_text.config(state=tk.NORMAL)
        self.rag_text.delete("1.0", tk.END)
        self.rag_text.config(state=tk.DISABLED)
        self.status_var.set("Chat cleared")
        self.latency_var.set("Latency: —")
        self._append_system_greeting()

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
        self.status_var.set(f"Retrieving context & querying ({mode})...")
        self.latency_var.set("Latency: ...")

        worker = threading.Thread(
            target=self._run_query, args=(question, mode), daemon=True
        )
        worker.start()

    def _run_query(self, question: str, mode: str) -> None:
        try:
            result = self.llm.ask(question, self.retriever, mode=mode)
            self.root.after(0, self._handle_success, result)
        except Exception as exc:
            self.root.after(0, self._handle_error, str(exc))

    def _handle_success(self, result: LLMResult) -> None:
        sources = ", ".join(r.chunk.chunk_id for r in result.retrieved) or "none"
        failover_info = (
            f" | Failover: {len(result.failover_notes)} fallback(s)"
            if result.failover_notes
            else ""
        )
        meta = (
            f"{result.provider} ({result.model}) | "
            f"{result.latency_ms:.0f} ms | Sources: {sources}{failover_info}"
        )
        self._append_chat("Corvit Assistant", result.answer, tag="bot_label", meta=meta)
        self._update_rag_inspector(result.retrieved)
        self.status_var.set(
            f"Provider: {result.provider} ({result.model}) | Sources: {sources}{failover_info}"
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


def run_cli(retriever: RAGRetriever, llm: AutoSwitchLLM) -> None:
    """Interactive terminal mode for the Corvit RAG chatbot."""
    mode = ROUTING_MODES[0]
    show_context = False

    print("Corvit Systems Rawalpindi — RAG Assistant (CLI Mode)")
    print(f"Indexed {len(retriever.chunks)} sections from {KNOWLEDGE_PATH.name}")
    print("Commands: /mode <1-4>, /context, /clear, /quit")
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
            llm.clear_history()
            print("[Conversation memory cleared]\n")
            continue
        if user_input.lower() == "/context":
            show_context = not show_context
            print(f"[RAG context display: {'ON' if show_context else 'OFF'}]\n")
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
            result = llm.ask(user_input, retriever, mode=mode)
            sources = ", ".join(r.chunk.chunk_id for r in result.retrieved) or "none"
            print(f"\nAssistant ({result.provider} / {result.model} | {result.latency_ms:.0f} ms | Sources: {sources}):")
            print(result.answer)
            if result.failover_notes:
                print("Failover notes:", " ; ".join(result.failover_notes))
            if show_context:
                print("\n--- Retrieved RAG Context ---")
                print(format_context_block(result.retrieved))
                print("-----------------------------")
            print()
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Corvit Systems Rawalpindi RAG Chatbot (Tkinter GUI or --cli)"
    )
    parser.add_argument(
        "--cli", action="store_true", help="Run in interactive terminal mode."
    )
    args = parser.parse_args()

    retriever = RAGRetriever(KNOWLEDGE_PATH)
    llm = AutoSwitchLLM()

    if args.cli:
        run_cli(retriever, llm)
    else:
        root = tk.Tk()
        CorvitChatbotGUI(root, retriever, llm)
        root.mainloop()


if __name__ == "__main__":
    main()
