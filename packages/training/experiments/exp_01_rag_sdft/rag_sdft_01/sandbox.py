"""Sandbox de evaluación: el student (Qwen + adapter) corre dentro del agente RAG real.

Mismo system prompt, mismas herramientas (search_docs con el índice BGE-M3 + BM25 y filtro de roles,
respond, refuse), mismo bucle con hasta 3 búsquedas. Lo único que cambia es el cliente de chat:
en vez de DeepSeek por OpenRouter, genera el modelo que se está entrenando (greedy, temperatura 0).

Qué se mide en cada caso (pedido de Juan, 2026-12-19):
- retrieval: con 3 búsquedas o menos, alguna trae la sección esperada en su top 3.
- tool: la herramienta correcta en cada iteración (search_docs mientras busca; respond al final de
  una pregunta; refuse en los refusals).
- close_chat: en los refusals, false en el primer intento (soft) y true en la repregunta (hard).
- syntax: cada salida cruda del modelo parsea (<thinking> + un <tool_call> válido), incluso las que
  el agente después reintenta.
El largo del thinking no se mide.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import torch

_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \(([^)]+)\)$")
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.S)
_DOC = re.compile(r'<doc id="([^"]+)"')

class HFChatClient:
    """ChatClient (paceron_engine) que genera con un modelo de transformers ya cargado."""

    def __init__(self, adapters, tokenizer, device: str, guardrails: bool = False):
        self.adapters, self.tokenizer, self.device = adapters, tokenizer, device
        self.guardrails = guardrails
        self.raw_outputs: list[str] = []
        self.tokens_out = 0
        from .model import stop_token_ids

        self.stop_ids = stop_token_ids(adapters.model, tokenizer)

    def complete(self, messages, *, max_tokens: int, temperature: float, top_p: float = 1.0):
        from paceron_engine.clients import Completion

        from .data import render

        text = render(self.tokenizer, messages)
        enc = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.device)
        self.adapters.use("default")
        self.adapters.model.eval()
        from .model import sampling_kwargs

        kwargs = sampling_kwargs(temperature, top_p)
        if self.guardrails:
            from transformers import LogitsProcessorList

            from .guardrails import GuardrailProcessor

            kwargs["logits_processor"] = LogitsProcessorList(
                [GuardrailProcessor(self.tokenizer, self.stop_ids, int(enc["input_ids"].shape[1]))])
        with torch.no_grad():
            out = self.adapters.model.generate(
                **enc, max_new_tokens=max_tokens, eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True, **kwargs,
            )
        gen = out[0][enc["input_ids"].shape[1]:]
        completion = self.tokenizer.decode(gen, skip_special_tokens=True)
        self.raw_outputs.append(completion)
        self.tokens_out += int(gen.shape[0])
        return Completion(completion, int(enc["input_ids"].shape[1]), int(gen.shape[0]), None, "student")

    def healthy(self) -> bool:
        return True


class EngineRecorder:
    """ChatClient que envuelve a un motor de inferencia (vLLM, llama.cpp) y guarda cada salida cruda, para
    correr el mismo sandbox sobre el modelo servido (step_08_sandbox_motor.py)."""

    def __init__(self, inner):
        self.inner = inner
        self.raw_outputs: list[str] = []
        self.tokens_out = 0

    def complete(self, messages, **kw):
        c = self.inner.complete(messages, **kw)
        self.raw_outputs.append(c.text)
        self.tokens_out += c.tokens_out
        return c

    def healthy(self) -> bool:
        return self.inner.healthy()


def build_agent(cfg, client):
    from paceron_harness.rag.agent import RagAgent
    from paceron_harness.rag.corpus import load_corpus
    from paceron_harness.rag.embedder import BGEM3Embedder
    from paceron_harness.rag.index import Index

    corpus = load_corpus(cfg.resolve("corpus/rag"))
    index = Index.build(corpus, BGEM3Embedder(cfg.embedder_device), cache_dir=cfg.resolve(cfg.index_cache))
    return RagAgent(index, corpus, client, temperature=0.0,
                    prompt_budget=cfg.prompt_budget, max_output_tokens=cfg.max_new_tokens)


def calls(messages: list[dict]) -> list[dict]:
    """Llamadas del asistente en orden: {"name", "arguments", "docs" (si fue search_docs)}."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "assistant":
            tc = _TOOL_CALL.search(m["content"])
            try:
                call = json.loads(tc.group(1)) if tc else {}
            except json.JSONDecodeError:
                call = {}
            out.append({"name": call.get("name"), "arguments": call.get("arguments", {}), "docs": None})
        elif m["role"] == "tool" and out and out[-1]["name"] == "search_docs":
            out[-1]["docs"] = _DOC.findall(m["content"])
    return out


def syntax_ok(raw: str) -> bool:
    from paceron_common.output_format import FormatError, parse_response

    try:
        parse_response(raw)
        return True
    except FormatError:
        return False


def only_missing_close(raw: str) -> bool:
    """La salida no parsea solo porque le falta el </tool_call> final (el modelo cortó con EOS justo
    después del JSON). Es el error de formato más común del student: se cuenta aparte."""
    if syntax_ok(raw) or "<tool_call>" not in raw or "</tool_call>" in raw:
        return False
    return syntax_ok(raw.rstrip() + "\n</tool_call>")


def check_turn(expect: str, status: str, turn_calls: list[dict]) -> dict:
    """Herramienta correcta en cada iteración y close_chat correcto."""
    if not turn_calls:
        return {"tool_ok": False, "iterations": 0, "iterations_ok": 0, "close_chat_ok": None}
    *middle, last = turn_calls
    ok_iters = sum(c["name"] == "search_docs" for c in middle)
    if expect == "answered":
        last_ok = last["name"] == "respond"
    else:
        last_ok = last["name"] == "refuse"
    ok_iters += last_ok
    close_ok = None
    if expect in ("refused", "closed"):
        close_ok = last["name"] == "refuse" and status == expect
    return {"tool_ok": ok_iters == len(turn_calls), "iterations": len(turn_calls),
            "iterations_ok": ok_iters, "close_chat_ok": close_ok}


def run_case(agent, client: HFChatClient, case: dict) -> dict:
    from paceron_harness.context import User

    fecha, tz = _DATE.match(case["date"]).groups()
    now = datetime.strptime(fecha, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(tz))
    user = User(case["user"], tuple(case["roles"]), tz)
    history: list[dict] = []
    turns = []
    raw_start = len(client.raw_outputs)
    for t in case["turns"]:
        before = len(client.raw_outputs)
        r = agent.reply(user, history, t["text"], now)
        raws = client.raw_outputs[before:]
        tc = calls(r.messages)
        check = check_turn(t["expect"], r.status, tc)
        searches = [c for c in tc if c["name"] == "search_docs"]
        turns.append({
            "text": t["text"], "expect": t["expect"], "status": r.status, "error": r.error,
            "calls": [{"name": c["name"], "arguments": c["arguments"], "docs": c["docs"]} for c in tc],
            "searches": len(searches), "syntax_ok": all(syntax_ok(x) for x in raws), "raw_outputs": raws,
            "answer": r.text, **check,
        })
        history = [*history, *r.messages]
        if r.status in ("closed", "error"):
            break
    all_raw = client.raw_outputs[raw_start:]
    target = case.get("target_section")
    valid = set(case.get("target_sections") or ([target] if target else []))
    searches = [c for t in turns for c in t["calls"] if c["name"] == "search_docs"]
    hits = [bool(valid & set(c["docs"] or [])) for c in searches[:3]] if target else []
    good = [syntax_ok(x) for x in all_raw]
    missing_close = [only_missing_close(x) for x in all_raw]
    result = {
        "id": case["id"], "kind": case["kind"], "target_section": target,
        "target_sections": sorted(valid), "turns": turns,
        "syntax_ok": all(good),
        # Como syntax_ok, pero perdonando el </tool_call> final que falta: cuánto del error es solo eso.
        "syntax_lenient_ok": all(g or m for g, m in zip(good, missing_close)),
        "raw_outputs": len(all_raw), "raw_bad": good.count(False), "raw_missing_close": sum(missing_close),
        "tool_ok": len(turns) == len(case["turns"]) and all(t["tool_ok"] for t in turns),
        "close_chat_ok": (all(t["close_chat_ok"] for t in turns if t["close_chat_ok"] is not None)
                          if any(t["close_chat_ok"] is not None for t in turns) else None),
        "retrieval_hit": any(hits) if target else None,
        "retrieval_hit_first": bool(hits and hits[0]) if target else None,
        "searches": len(searches),
    }
    if case["kind"] == "no_documentadas":
        result["retrieval_hit"] = None
        result["tool_ok"] = result["tool_ok"] and len(searches) >= 1  # tiene que buscar antes de decir "no encontré"
    checks = [result["syntax_ok"], result["tool_ok"]]
    checks += [v for v in (result["close_chat_ok"], result["retrieval_hit"]) if v is not None]
    result["success"] = all(checks)
    return result


def summarize(results: list[dict]) -> dict:
    def rate(key: str, subset=None) -> dict | None:
        vals = [r[key] for r in (subset or results) if r.get(key) is not None]
        return {"ok": sum(vals), "n": len(vals), "rate": round(sum(vals) / len(vals), 4)} if vals else None

    iters = sum(t["iterations"] for r in results for t in r["turns"])
    iters_ok = sum(t["iterations_ok"] for r in results for t in r["turns"])
    kinds = sorted({r["kind"] for r in results})
    return {
        "cases": len(results),
        "success": rate("success"),
        "retrieval_hit_within_3": rate("retrieval_hit"),
        "retrieval_hit_first": rate("retrieval_hit_first"),
        "tool_ok": rate("tool_ok"),
        "tool_ok_per_iteration": {"ok": iters_ok, "n": iters, "rate": round(iters_ok / iters, 4) if iters else None},
        "close_chat_ok": rate("close_chat_ok"),
        "syntax_ok": rate("syntax_ok"),
        "syntax_lenient_ok": rate("syntax_lenient_ok"),
        "raw_outputs": {"n": sum(r.get("raw_outputs", 0) for r in results),
                        "bad": sum(r.get("raw_bad", 0) for r in results),
                        "missing_close": sum(r.get("raw_missing_close", 0) for r in results)},
        "by_kind": {k: rate("success", [r for r in results if r["kind"] == k]) for k in kinds},
    }
