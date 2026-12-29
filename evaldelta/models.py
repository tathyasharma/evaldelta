"""Two ways to reach a chat model. Both expose chat(system, user, max_tokens)."""

import json
import os
import urllib.request


class LocalModel:
    """A GGUF file run in this process with llama.cpp. Greedy decoding."""

    def __init__(self, path: str, threads: int = 4, context: int = 2048):
        from llama_cpp import Llama

        self.llm = Llama(path, n_ctx=context, n_threads=threads, verbose=False, seed=0)

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        reply = self.llm.create_chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return reply["choices"][0]["message"]["content"].strip()


class HttpModel:
    """Any OpenAI-compatible endpoint: vLLM, Ollama, llama-server or a hosted API."""

    def __init__(self, base_url: str, model: str, key_env: str = "LLM_API_KEY"):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.key = os.environ.get(key_env, "")

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            reply = json.load(response)
        return (reply["choices"][0]["message"]["content"] or "").strip()


def load_model(config: dict, threads: int = 4):
    if "path" in config:
        return LocalModel(config["path"], threads)
    return HttpModel(config["base_url"], config["name"], config.get("key_env", "LLM_API_KEY"))
