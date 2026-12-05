# Active Model Reference Rules

Use only the active model IDs listed below when configuring or calling Google Gemini and Groq APIs in this project.

## Google Gemini (`google-genai`)

### Text & Multimodal Generation Models
- `gemini-4-hydrogen` — Flagship high-capability reasoning and generation model
- `gemini-4-neon` — Balanced Gemini 4 general-purpose model
- `gemini-4-carbon` — Fast, cost-efficient Gemini 4 model
- `gemini-3.8-flash` — Latest high-speed Gemini 3.x Flash model
- `gemini-3.7-flash` — Fast Gemini 3.x Flash model
- `gemini-3.5-flash-lite` — Lightweight, ultra-low-latency Flash model

### Specialized Models
- `gemini-decision-1` — Decision-making / agentic routing model
- `gemini-embedding-2` — Text/multimodal embedding model (do not use for `generate_content` text chat)

### Environment Variable
- Primary: `GEMINI_API_KEY` (project `.env` fallback: `Gemini_API_Keys`)

---

## Groq (`groq`)

### Text Generation Models
- `openai/gpt-oss-120b` — Large 120B open-weight reasoning/text model
- `openai/gpt-oss-20b` — Fast 20B open-weight reasoning/text model
- `qwen/qwen3.8-27b` — Qwen 3.8 27B text generation model (org OTPM limit: 1000; pass `max_tokens=512` or `<= 1000`)
- `allam-2-7b` — ALLaM 2 7B bilingual Arabic/English text model
- `llama-3.3-70b-versatile` — Legacy Llama 3.3 70B *(note: returns `404 model_not_found` on current Groq org)*
- `llama-3.1-8b-instant` — Legacy Llama 3.1 8B *(note: returns `404 model_not_found` on current Groq org)*

### Safety & Moderation Models
- `openai/gpt-oss-safeguard-20b` — OpenAI GPT-OSS 20B policy-based safety classifier
- `meta-llama/llama-prompt-guard-2-86m` — Prompt injection & jailbreak detection (86M)
- `meta-llama/llama-prompt-guard-2-22m` — Lightweight prompt injection & jailbreak detection (22M)
- `meta-llama/llama-guard-4-12b` — Llama Guard 4 12B content moderation (if enabled on org)

### Audio & Speech Models
- `whisper-large-v3` — High-accuracy multilingual audio transcription and translation
- `whisper-large-v3-turbo` — Low-latency, high-throughput audio transcription
- `canopylabs/orpheus-v1-english` — English text-to-speech model
- `canopylabs/orpheus-arabic-saudi` — Arabic (Saudi) text-to-speech model

### Environment Variable
- Primary: `GROQ_API_KEY` (project `.env` fallback: `Groq_API_key`)
