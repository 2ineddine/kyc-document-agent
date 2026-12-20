"""Client of the self-hosted model (Ollama's OpenAI-compatible API).

Three guarantees:

- **Documents stay on the server.** The endpoint must resolve to a loopback or private
  address; any public host is refused before a request is made (``LocalOnlyError``).
- **The answer is valid JSON of the expected schema.** The Pydantic schema is sent as
  ``response_format = json_schema``: Ollama (llama.cpp grammars) constrains
  decoding to it. Pydantic then validates types and formats; on failure the model is asked
  again with the validation errors, up to ``max_retries`` times.
- **Every answer is reproducible.** Temperature 0, and answers are cached on disk under a hash
  of (model, prompts, schema), so a re-run returns the same output without calling the model.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)


def decoding_schema(model: type[BaseModel]) -> dict:
    """JSON schema for constrained decoding: every key required (values stay nullable).

    Pydantic leaves fields with defaults out of ``required``; a grammar built from that schema
    lets the model skip keys, and small models then skip many. Requiring every key makes the model
    answer each field, with null when it is absent.
    """
    schema = model.model_json_schema()
    for obj in [schema, *schema.get("$defs", {}).values()]:
        if obj.get("type") == "object" and "properties" in obj:
            obj["required"] = list(obj["properties"])
            obj["additionalProperties"] = False
    return schema


class LocalOnlyError(RuntimeError):
    """The configured model endpoint is not on this machine or its private network."""


def assert_local(base_url: str) -> None:
    host = urlparse(base_url).hostname
    if not host:
        raise LocalOnlyError(f"no host in {base_url!r}")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror as err:
        raise LocalOnlyError(f"cannot resolve {host!r}") from err
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%")[0])
        if not (ip.is_loopback or ip.is_private):
            raise LocalOnlyError(
                f"{host} resolves to the public address {ip}: documents must not leave the server "
                "(set llm.allow_remote only for a host you control)"
            )


@dataclass
class CallMeta:
    model: str
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: int = 0
    cached: bool = False
    errors: list[str] = field(default_factory=list)
    key: str = ""
    server_restarts: int = 0  # requests retried because the model server had crashed (out of memory)


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_s: float = 900,
        max_retries: int = 2,
        cache_dir: Path | None = None,
        allow_remote: bool = False,
        seed: int = 0,
    ):
        if not allow_remote:
            assert_local(base_url)
        from openai import OpenAI

        self.client = OpenAI(
            base_url=base_url, api_key="not-needed-for-a-local-server", timeout=timeout_s, max_retries=0
        )
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.max_retries, self.cache_dir, self.seed = max_retries, cache_dir, seed

    def _key(self, system: str, user: str, schema: dict) -> str:
        blob = json.dumps(
            [self.model, self.temperature, system, user, schema], sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def _create(self, meta: CallMeta, **kwargs):
        """One request. A crashed or restarting server (on a laptop: the runner killed for lack of
        memory, which Ollama restarts) is waited for, three times; a timeout is not retried.
        Returns the response and the seconds spent waiting."""
        from openai import APIConnectionError, APITimeoutError, InternalServerError

        waited = 0.0
        for wait in (20, 60, 120, None):
            try:
                return self.client.chat.completions.create(**kwargs), waited
            except APITimeoutError:
                raise
            except (InternalServerError, APIConnectionError) as err:
                if wait is None:
                    raise
                meta.server_restarts += 1
                log.warning("model server error (%s); retrying in %d s", err, wait)
                time.sleep(wait)
                waited += wait
        raise AssertionError("unreachable")

    def structured(
        self, system: str, user: str, schema: type[BaseModel], name: str, max_tokens: int | None = None
    ) -> tuple[BaseModel, CallMeta]:
        """Ask for a JSON object of ``schema``; return the validated object and call metadata."""
        json_schema = decoding_schema(schema)
        key = self._key(system, user, json_schema)
        meta = CallMeta(model=self.model, key=key[:16])
        cached = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cached and cached.exists():
            data = json.loads(cached.read_text())
            meta.cached, meta.seconds = True, data["seconds"]
            meta.prompt_tokens, meta.completion_tokens = data["prompt_tokens"], data["completion_tokens"]
            meta.attempts, meta.errors = data["attempts"], data["errors"]
            return schema.model_validate_json(data["content"]), meta

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response_format = {"type": "json_schema", "json_schema": {"name": name, "schema": json_schema}}
        t0 = time.perf_counter()
        last_error: Exception | None = None
        waited = 0.0
        for attempt in range(1, self.max_retries + 2):
            meta.attempts = attempt
            resp, w = self._create(
                meta,
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                response_format=response_format,
                seed=self.seed,
            )
            waited += w
            content = resp.choices[0].message.content or ""
            if resp.usage:
                meta.prompt_tokens += resp.usage.prompt_tokens
                meta.completion_tokens += resp.usage.completion_tokens
            try:
                obj = schema.model_validate_json(content)
            except ValidationError as err:
                last_error = err
                errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()[:10])
                meta.errors.append(errors)
                log.debug("validation failed (attempt %d): %s", attempt, errors)
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"This JSON does not validate: {errors}. Return the corrected JSON.",
                    },
                ]
                continue
            meta.seconds = time.perf_counter() - t0 - waited
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(
                    json.dumps(
                        {
                            "content": content,
                            "seconds": meta.seconds,
                            "prompt_tokens": meta.prompt_tokens,
                            "completion_tokens": meta.completion_tokens,
                            "attempts": meta.attempts,
                            "errors": meta.errors,
                        },
                        ensure_ascii=False,
                    )
                )
            return obj, meta
        raise ExtractionError(f"no valid answer after {meta.attempts} attempts: {last_error}", meta)


class ExtractionError(RuntimeError):
    def __init__(self, message: str, meta: CallMeta):
        super().__init__(message)
        self.meta = meta
