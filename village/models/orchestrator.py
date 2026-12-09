"""The orchestrator / judge: Gemma 4 12B (QAT Q4_0 GGUF) served by a llama-server child process.

It never needs hooks, so it runs in llama.cpp, and every structured answer is constrained by a JSON schema (the
server compiles the schema to a grammar, so the output always parses). The grammar fixes the shape, not the numbers:
with "minimum"/"maximum" 0..1 on a field the model still answered 3 (measured), so callers clamp numeric fields.
Calls go through the same scheduler lock as the villagers: while the orchestrator generates, no villager does.

A batch of independent prompts (judging many replies) is sent to the server's parallel slots at once. That is still
one model generating, in one batch, under the one lock. Slots cost VRAM whether used or not (measured: the 6.5 GB
GGUF takes 7.69 GB with one 8192-token slot, 8.15 GB with two, 9.22 GB with four; a smaller micro-batch or an 8-bit
KV cache saves 0.1-0.4 GB more and was not worth it). The village runs with one slot, where a batch is simply
answered in turn; offline benchmarks that do not hold six villagers pass slots=4 (a batch of 8 verdicts: 3.9 s).
"""
import atexit
import json
import math
import os
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from huggingface_hub import hf_hub_download

from .registry import ORCH_FILE, ORCH_REPO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERVER = os.path.join(ROOT, "bin", "llama", "llama-server.exe")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Orchestrator:
    def __init__(self, gate=None, ctx_per_slot=8192, slots=1, port=None):
        self.gate = gate if gate is not None else threading.RLock()
        self.ctx_per_slot, self.slots = ctx_per_slot, slots
        self.port = port or _free_port()
        self.proc = None
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=600)
        self.load_s = None

    # ---------- the child process ----------
    @staticmethod
    def sweep_orphans():
        """A run that is killed leaves its llama-server behind, holding 8 to 10 GB of the card; the next run then
        spills into shared memory and takes minutes where it took seconds (met twice in phase 3). Before starting
        ours: stop servers of this project whose parent process is gone."""
        if os.name != "nt":
            return
        ps = ("$all = Get-CimInstance Win32_Process; $ids = $all.ProcessId; "
              "$all | Where-Object { $_.Name -eq 'llama-server.exe' -and $_.ExecutablePath -eq '" + SERVER + "' -and "
              "($ids -notcontains $_.ParentProcessId) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def start(self):
        if self.proc is not None:
            return self
        if not os.path.exists(SERVER):
            raise RuntimeError(f"llama-server not found at {SERVER} (see README: bin/llama)")
        self.sweep_orphans()
        model = hf_hub_download(ORCH_REPO, ORCH_FILE)
        os.makedirs(os.path.join(ROOT, "data", "logs"), exist_ok=True)
        self._log = open(os.path.join(ROOT, "data", "logs", "llama-server.log"), "w", encoding="utf-8")
        cmd = [SERVER, "-m", model, "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "999",
               "-c", str(self.ctx_per_slot * self.slots), "-np", str(self.slots), "--jinja", "--no-webui",
               "--reasoning-budget", "0"]
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        atexit.register(self.stop)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited while loading; see data/logs/llama-server.log")
            try:
                if self.http.get("/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() - t0 > 300:
                self.stop()
                raise RuntimeError("llama-server did not become ready in 300 s")
            time.sleep(0.5)
        self.load_s = time.time() - t0
        return self

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
            self._log.close()

    # ---------- calls ----------
    def _one(self, messages, schema, max_tokens, temperature, top_logprobs):
        # Gemma 4's template thinks by default (its first token is then "<|channel>", measured with and without
        # --reasoning-budget 0). With enable_thinking off the answer starts at once, so the first token's
        # log-probabilities are the score digit's: ('0', -0.01), ('1', -4.59), ... on a one-digit rating.
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        if top_logprobs:
            body["logprobs"], body["top_logprobs"] = True, top_logprobs
        r = self.http.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        text = ch["message"].get("content") or ""
        out = {"text": text, "finish": ch.get("finish_reason")}
        if schema is not None:
            out["json"] = json.loads(text)
        if top_logprobs:
            out["logprobs"] = (ch.get("logprobs") or {}).get("content") or []
        return out

    def chat_many(self, prompts, schema=None, max_tokens=256, temperature=0.0, top_logprobs=0):
        """One answer per prompt (a prompt is a user string or a message list), the batch run on the server's
        parallel slots. With schema: each result has "json", the parsed schema-constrained answer."""
        msgs = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts]
        with self.gate:
            if len(msgs) == 1:
                return [self._one(msgs[0], schema, max_tokens, temperature, top_logprobs)]
            with ThreadPoolExecutor(self.slots) as ex:
                return list(ex.map(lambda m: self._one(m, schema, max_tokens, temperature, top_logprobs), msgs))

    def score(self, prompts):
        """The expected value of a 0-9 score digit, one per prompt: the Explorer's judge (brain._ev) re-created from
        llama.cpp's token log-probabilities. A prompt must ask for exactly one digit; the answer's first token is
        read, the probability mass on the ten digits is renormalized and averaged (so a judge torn between 6 and 8
        says 7, not whichever digit sampling happens to pick). NaN when no digit is among the top tokens."""
        out = []
        for o in self.chat_many(prompts, max_tokens=1, top_logprobs=20):
            p = {}
            for t in (o["logprobs"][0]["top_logprobs"] if o["logprobs"] else []):
                tok = t["token"].strip()
                if len(tok) == 1 and tok in "0123456789":
                    p[int(tok)] = p.get(int(tok), 0.0) + math.exp(t["logprob"])
            z = sum(p.values())
            out.append(sum(d * v for d, v in p.items()) / z if z > 0 else float("nan"))
        return out

    def chat(self, prompt, schema=None, max_tokens=256, temperature=0.0, top_logprobs=0):
        return self.chat_many([prompt], schema, max_tokens, temperature, top_logprobs)[0]
