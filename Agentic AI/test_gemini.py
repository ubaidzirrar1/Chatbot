import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext, ttk

from dotenv import load_dotenv
from google import genai

GEMINI_TEXT_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
)


def format_api_error(exc: Exception) -> str:
    """Format SDK exceptions into a concise, readable message."""
    raw = str(exc)
    if "429 RESOURCE_EXHAUSTED" in raw:
        return (
            "Quota / Rate Limit Error (429 RESOURCE_EXHAUSTED):\n"
            "This model has 0 free-tier quota or exceeded its rate limit on your API key.\n"
            "Try switching to gemini-3.8-flash, gemini-3.7-flash, or gemini-3.5-flash-lite.\n\n"
            f"Details: {raw}"
        )
    if "503 UNAVAILABLE" in raw:
        return (
            "Service Temporarily Unavailable (503 UNAVAILABLE):\n"
            "The selected model is experiencing high demand. Retry shortly or switch to gemini-3.8-flash.\n\n"
            f"Details: {raw}"
        )
    return f"{type(exc).__name__}: {raw}"


def load_gemini_api_key() -> str:
    """Load the Gemini API key from the project's .env file or environment."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path)
    load_dotenv()
    return (os.getenv("GEMINI_API_KEY") or os.getenv("Gemini_API_Keys") or "").strip()


class GeminiTesterApp:
    """Standalone Tkinter GUI for testing Google Gemini text models."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Gemini API Tester")
        self.root.geometry("780x620")
        self.root.minsize(600, 480)

        self.api_key = load_gemini_api_key()
        self.is_running = False

        self._build_ui()

    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Top control bar
        controls = ttk.Frame(main_frame)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(controls, text="Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.model_var = tk.StringVar(value=GEMINI_TEXT_MODELS[0])
        self.model_combo = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=GEMINI_TEXT_MODELS,
            state="readonly",
            width=28,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 12))

        self.send_btn = ttk.Button(controls, text="Send Prompt", command=self.on_send)
        self.send_btn.pack(side=tk.LEFT, padx=(0, 6))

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
        self.model_combo.config(state=tk.DISABLED if busy else "readonly")

    def on_clear(self) -> None:
        if self.is_running:
            return
        self.prompt_text.delete("1.0", tk.END)
        self._set_output("")
        self.status_var.set("Status: Ready")
        self.latency_var.set("Latency: —")

    def on_send(self) -> str:
        if self.is_running:
            return "break"

        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            self.status_var.set("Status: Validation error")
            self._set_output("Please enter a prompt before sending.", is_error=True)
            return "break"

        if not self.api_key:
            self.api_key = load_gemini_api_key()
        if not self.api_key:
            self.status_var.set("Status: Configuration error")
            self._set_output(
                "Missing Gemini API key. Add GEMINI_API_KEY (or Gemini_API_Keys) to .env.",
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
            args=(model_id, prompt),
            daemon=True,
        )
        worker.start()
        return "break"

    def _run_request(self, model_id: str, prompt: str) -> None:
        start = time.perf_counter()
        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            text = getattr(response, "text", None) or "[Empty response returned]"
            self.root.after(0, self._handle_success, text, elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            error_msg = format_api_error(exc)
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
    GeminiTesterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
