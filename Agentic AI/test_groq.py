import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext, ttk

from dotenv import load_dotenv
from groq import Groq

GROQ_TEXT_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
)

NON_TEXT_PREFIXES = ("whisper-", "canopylabs/", "meta-llama/llama-prompt-guard")
NON_TEXT_KEYWORDS = ("safeguard", "guard", "whisper", "orpheus", "tts")


def load_groq_api_key() -> str:
    """Load the Groq API key from the project's .env file or environment."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path)
    load_dotenv()
    return (os.getenv("GROQ_API_KEY") or os.getenv("Groq_API_key") or "").strip()


def is_text_chat_model(model_id: str) -> bool:
    """Return True if a Groq model ID is intended for standard text chat."""
    lower = model_id.lower()
    if lower.startswith(NON_TEXT_PREFIXES):
        return False
    return not any(keyword in lower for keyword in NON_TEXT_KEYWORDS)


class GroqTesterApp:
    """Standalone Tkinter GUI for testing Groq text models."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Groq API Tester")
        self.root.geometry("800x620")
        self.root.minsize(640, 480)

        self.api_key = load_groq_api_key()
        self.is_running = False

        self._build_ui()

    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Top control bar
        controls = ttk.Frame(main_frame)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(controls, text="Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.model_var = tk.StringVar(value=GROQ_TEXT_MODELS[0])
        self.model_combo = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=GROQ_TEXT_MODELS,
            state="readonly",
            width=26,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(controls, text="Max Tokens:").pack(side=tk.LEFT, padx=(0, 4))
        self.max_tokens_var = tk.StringVar(value="512")
        self.max_tokens_spin = ttk.Spinbox(
            controls,
            from_=64,
            to=8192,
            increment=128,
            textvariable=self.max_tokens_var,
            width=7,
        )
        self.max_tokens_spin.pack(side=tk.LEFT, padx=(0, 10))

        self.send_btn = ttk.Button(controls, text="Send Prompt", command=self.on_send)
        self.send_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.refresh_btn = ttk.Button(
            controls, text="Refresh Models", command=self.on_refresh_models
        )
        self.refresh_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.clear_btn = ttk.Button(controls, text="Clear", command=self.on_clear)
        self.clear_btn.pack(side=tk.LEFT)

        key_text = "API Key: Loaded" if self.api_key else "API Key: Missing"
        key_color = "#15803d" if self.api_key else "#b91c1c"
        self.key_label = tk.Label(controls, text=key_text, fg=key_color)
        self.key_label.pack(side=tk.RIGHT)

        # Prompt section
        ttk.Label(main_frame, text="Prompt (Ctrl+Enter to send):").pack(anchor=tk.W)
        self.prompt_text = scrolledtext.ScrolledText(
            main_frame, height=7, wrap=tk.WORD, font=("Segoe UI", 10)
        )
        self.prompt_text.pack(fill=tk.X, pady=(4, 10))
        self.prompt_text.bind("<Control-Return>", lambda _event: self.on_send())

        # Status & latency bar
        status_bar = ttk.Frame(main_frame)
        status_bar.pack(fill=tk.X, pady=(0, 6))

        self.status_var = tk.StringVar(value="Status: Ready")
        self.latency_var = tk.StringVar(value="Latency: —")
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Label(status_bar, textvariable=self.latency_var).pack(side=tk.RIGHT)

        # Output section
        ttk.Label(main_frame, text="Response / Error:").pack(anchor=tk.W)
        self.output_text = scrolledtext.ScrolledText(
            main_frame, wrap=tk.WORD, font=("Segoe UI", 10), state=tk.DISABLED
        )
        self.output_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.output_text.tag_configure("error", foreground="#b91c1c")

    def _set_output(self, text: str, is_error: bool = False) -> None:
        self.output_text.config(state=tk.NORMAL)
        self.output_text.delete("1.0", tk.END)
        if is_error:
            self.output_text.insert(tk.END, text, "error")
        else:
            self.output_text.insert(tk.END, text)
        self.output_text.config(state=tk.DISABLED)

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        self.send_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.refresh_btn.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.max_tokens_spin.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.model_combo.config(state=tk.DISABLED if busy else "readonly")

    def on_clear(self) -> None:
        if self.is_running:
            return
        self.prompt_text.delete("1.0", tk.END)
        self._set_output("")
        self.status_var.set("Status: Ready")
        self.latency_var.set("Latency: —")

    def on_refresh_models(self) -> None:
        if self.is_running:
            return
        if not self.api_key:
            self.api_key = load_groq_api_key()
        if not self.api_key:
            self.status_var.set("Status: Configuration error")
            self._set_output(
                "Missing Groq API key. Add GROQ_API_KEY (or Groq_API_key) to .env.",
                is_error=True,
            )
            return

        self._set_busy(True)
        self.status_var.set("Status: Refreshing models...")
        worker = threading.Thread(target=self._run_refresh_models, daemon=True)
        worker.start()

    def _run_refresh_models(self) -> None:
        start = time.perf_counter()
        try:
            client = Groq(api_key=self.api_key)
            models_resp = client.models.list()
            text_models = sorted(
                m.id
                for m in (models_resp.data or [])
                if m.id and is_text_chat_model(m.id)
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.root.after(0, self._handle_refresh_success, text_models, elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.root.after(
                0, self._handle_error, f"{type(exc).__name__}: {exc}", elapsed_ms
            )

    def _handle_refresh_success(self, models: list[str], elapsed_ms: float) -> None:
        if models:
            self.model_combo.config(values=models)
            if self.model_var.get() not in models:
                self.model_var.set(models[0])
            self.status_var.set(f"Status: Loaded {len(models)} text models")
        else:
            self.status_var.set("Status: No text models returned")
        self.latency_var.set(f"Latency: {elapsed_ms:.0f} ms ({elapsed_ms / 1000:.2f} s)")
        self._set_busy(False)

    def on_send(self) -> str:
        if self.is_running:
            return "break"

        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            self.status_var.set("Status: Validation error")
            self._set_output("Please enter a prompt before sending.", is_error=True)
            return "break"

        try:
            max_tokens = int(self.max_tokens_var.get().strip())
            if max_tokens <= 0:
                raise ValueError
        except ValueError:
            self.status_var.set("Status: Validation error")
            self._set_output("Max Tokens must be a positive integer.", is_error=True)
            return "break"

        if not self.api_key:
            self.api_key = load_groq_api_key()
        if not self.api_key:
            self.status_var.set("Status: Configuration error")
            self._set_output(
                "Missing Groq API key. Add GROQ_API_KEY (or Groq_API_key) to .env.",
                is_error=True,
            )
            return "break"

        model_id = self.model_var.get().strip()
        self._set_busy(True)
        self.status_var.set(f"Status: Calling {model_id}...")
        self.latency_var.set("Latency: ...")
        self._set_output("")

        worker = threading.Thread(
            target=self._run_request,
            args=(model_id, prompt, max_tokens),
            daemon=True,
        )
        worker.start()
        return "break"

    def _run_request(self, model_id: str, prompt: str, max_tokens: int) -> None:
        start = time.perf_counter()
        try:
            client = Groq(api_key=self.api_key)
            completion = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            text = ""
            if completion.choices:
                text = completion.choices[0].message.content or ""
            if not text:
                text = "[Empty response returned]"
            self.root.after(0, self._handle_success, text, elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            error_msg = f"{type(exc).__name__}: {exc}"
            self.root.after(0, self._handle_error, error_msg, elapsed_ms)

    def _handle_success(self, text: str, elapsed_ms: float) -> None:
        self.status_var.set("Status: Success")
        self.latency_var.set(f"Latency: {elapsed_ms:.0f} ms ({elapsed_ms / 1000:.2f} s)")
        self._set_output(text, is_error=False)
        self._set_busy(False)

    def _handle_error(self, error_msg: str, elapsed_ms: float) -> None:
        self.status_var.set("Status: Error")
        self.latency_var.set(f"Latency: {elapsed_ms:.0f} ms ({elapsed_ms / 1000:.2f} s)")
        self._set_output(error_msg, is_error=True)
        self._set_busy(False)


def main() -> None:
    root = tk.Tk()
    GroqTesterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
