"""Provider-agnostic LLM / VLM client with per-call logging.

Contribution: Chen ZiHan and Qiu Yuxin (joint) - shared infrastructure used by Tasks 2-5.

Supported providers
  openai         OpenAI Chat Completions (gpt-5-mini, gpt-5-nano, gpt-4o-mini)
  gemini         Google AI Studio via the google-genai SDK (gemini-3.6-flash ...)
  openai_compat  any OpenAI-compatible endpoint (Qwen/DashScope, local Ollama)
  mock           offline stand-in used by the unit tests / --mock mode

Every call is written to logs/calls.jsonl (stage, model, latency, tokens,
list-price cost) - these logs feed the Task 3 and Task 5 evaluations.
API keys are read from environment variables only; never commit them.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, asdict

# USD per 1M tokens (list prices, Sep 2026 - check the providers' pricing pages
# and update config/models.yaml if they change).
DEFAULT_PRICING = {
    'gpt-5-mini': (0.25, 2.00),
    'gpt-5-nano': (0.05, 0.40),
    'gpt-4o-mini': (0.15, 0.60),
    'gemini-2.5-flash': (0.30, 2.50),
    'gemini-2.5-flash-lite': (0.10, 0.40),
}


@dataclass
class LLMResponse:
    text: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    provider: str = ''
    model: str = ''


class CallLogger:
    """Thread-safe JSONL logger + in-memory totals."""

    def __init__(self, path: str | None = 'logs/calls.jsonl', session: str | None = None):
        self.path = path
        self.session = session or time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:4]
        self.records: list[dict] = []
        self._lock = threading.Lock()
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def log(self, **rec):
        rec = {'ts': time.time(), 'session': self.session, **rec}
        with self._lock:
            self.records.append(rec)
            if self.path:
                with open(self.path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    def totals(self, since: int = 0) -> dict:
        recs = self.records[since:]
        return {
            'calls': len(recs),
            'cost_usd': sum(r.get('cost_usd', 0.0) for r in recs),
            'latency_s': sum(r.get('latency_s', 0.0) for r in recs),
            'input_tokens': sum(r.get('input_tokens', 0) for r in recs),
            'output_tokens': sum(r.get('output_tokens', 0) for r in recs),
        }


def encode_jpeg(image_bgr, max_side: int | None = 768, quality: int = 85) -> bytes:
    import cv2
    img = image_bgr
    if max_side:
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return buf.tobytes()


def _is_transient(err: Exception) -> bool:
    s = f'{type(err).__name__} {err}'.lower()
    return any(k in s for k in ('rate', '429', '500', '502', '503', '504', 'timeout',
                                'overloaded', 'unavailable', 'connection', 'resource_exhausted'))


class BaseClient:
    provider = 'base'

    def __init__(self, model: str, logger: CallLogger | None = None, pricing: dict | None = None,
                 max_retries: int = 3, jpeg_max_side: int = 768, name: str | None = None, **_):
        self.model = model
        self.logger = logger
        self.pricing = dict(DEFAULT_PRICING)
        if pricing:
            self.pricing.update({k: tuple(v) for k, v in pricing.items()})
        self.max_retries = max_retries
        self.jpeg_max_side = jpeg_max_side
        self.name = name or f'{self.provider}:{model}'

    # messages: [{'role': 'system'|'user'|'assistant', 'content': str}]
    # images:   [(label, bgr ndarray)] attached to the last user message
    def complete(self, messages, images=None, json_mode=False, max_tokens=800, stage='') -> LLMResponse:
        images = images or []
        encoded = [(lbl, encode_jpeg(img, self.jpeg_max_side)) for lbl, img in images] \
            if self.provider != 'mock' else images
        last_err = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                text, tin, tout = self._call(messages, encoded, json_mode, max_tokens, stage)
                lat = time.perf_counter() - t0
                pin, pout = self.pricing.get(self.model, (0.0, 0.0))
                cost = (tin * pin + tout * pout) / 1e6
                resp = LLMResponse(text or '', lat, tin, tout, cost, self.provider, self.model)
                if self.logger:
                    self.logger.log(stage=stage, **{k: v for k, v in asdict(resp).items() if k != 'text'},
                                    n_images=len(images), attempt=attempt,
                                    prompt=messages[-1]['content'][-400:], response=resp.text[:800])
                return resp
            except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                last_err = e
                if self.logger:
                    self.logger.log(stage=stage, provider=self.provider, model=self.model,
                                    error=str(e)[:300], attempt=attempt,
                                    latency_s=time.perf_counter() - t0)
                if attempt < self.max_retries and _is_transient(e):
                    time.sleep(min(20.0, 2.0 * 2 ** attempt))
                    continue
                break
        raise RuntimeError(f'{self.name} call failed: {last_err}') from last_err

    def _call(self, messages, images, json_mode, max_tokens, stage):
        raise NotImplementedError


class OpenAIClient(BaseClient):
    provider = 'openai'

    def __init__(self, model, api_key_env='OPENAI_API_KEY', base_url=None, image_detail='low',
                 reasoning_effort='minimal', temperature=None, timeout=60, json_mode=True, **kw):
        super().__init__(model, **kw)
        from openai import OpenAI
        key = os.environ.get(api_key_env) or ('ollama' if base_url and 'localhost' in base_url else None)
        if not key:
            raise RuntimeError(f'environment variable {api_key_env} is not set')
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)
        self.image_detail = image_detail
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.json_mode = json_mode      # False: endpoint mangles response_format (some OpenRouter free models)

    def _call(self, messages, images, json_mode, max_tokens, stage):
        import base64
        msgs = [dict(m) for m in messages]
        if images:
            parts = [{'type': 'text', 'text': msgs[-1]['content']}]
            for label, jpg in images:
                url = {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode()}
                if self.image_detail:
                    url['detail'] = self.image_detail
                parts.append({'type': 'text', 'text': label})
                parts.append({'type': 'image_url', 'image_url': url})
            msgs[-1]['content'] = parts
        kwargs = dict(model=self.model, messages=msgs, max_completion_tokens=max_tokens)
        if json_mode and self.json_mode:
            kwargs['response_format'] = {'type': 'json_object'}
        if self.reasoning_effort:
            kwargs['reasoning_effort'] = self.reasoning_effort
        if self.temperature is not None:
            kwargs['temperature'] = self.temperature
        for _ in range(3):
            try:
                r = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # drop parameters the model does not support
                msg = str(e).lower()
                dropped = False
                for p in ('reasoning_effort', 'temperature', 'response_format'):
                    if p in kwargs and p in msg and ('unsupported' in msg or 'not support' in msg
                                                     or 'unrecognized' in msg or 'invalid' in msg):
                        kwargs.pop(p)
                        dropped = True
                if not dropped:
                    raise
        u = r.usage
        return (r.choices[0].message.content or '',
                getattr(u, 'prompt_tokens', 0) or 0, getattr(u, 'completion_tokens', 0) or 0)


class OpenAICompatClient(OpenAIClient):
    provider = 'openai_compat'

    def __init__(self, model, **kw):
        kw.setdefault('image_detail', None)
        kw.setdefault('reasoning_effort', None)
        super().__init__(model, **kw)


class GeminiClient(BaseClient):
    provider = 'gemini'

    def __init__(self, model, api_key_env='GEMINI_API_KEY', thinking_budget=0, temperature=0.0,
                 media_resolution='low', timeout=60, **kw):
        super().__init__(model, **kw)
        from google import genai
        from google.genai import types
        key = os.environ.get(api_key_env) or os.environ.get('GOOGLE_API_KEY')
        if not key:
            raise RuntimeError(f'environment variable {api_key_env} is not set')
        self.types = types
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout * 1000))
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.media_resolution = media_resolution

    def _call(self, messages, images, json_mode, max_tokens, stage):
        t = self.types
        system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system')
        contents = []
        convo = [m for m in messages if m['role'] != 'system']
        for i, m in enumerate(convo):
            parts = [t.Part.from_text(text=m['content'])]
            if i == len(convo) - 1:
                for label, jpg in images:
                    parts.append(t.Part.from_text(text=label))
                    parts.append(t.Part.from_bytes(data=jpg, mime_type='image/jpeg'))
            contents.append(t.Content(role='model' if m['role'] == 'assistant' else 'user', parts=parts))
        cfg = dict(system_instruction=system or None, max_output_tokens=max_tokens,
                   temperature=self.temperature)
        if json_mode:
            cfg['response_mime_type'] = 'application/json'
        if self.thinking_budget is not None:
            cfg['thinking_config'] = t.ThinkingConfig(thinking_budget=self.thinking_budget)
        if images and self.media_resolution:
            cfg['media_resolution'] = {
                'low': t.MediaResolution.MEDIA_RESOLUTION_LOW,
                'medium': t.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                'high': t.MediaResolution.MEDIA_RESOLUTION_HIGH}[self.media_resolution]
        try:
            r = self.client.models.generate_content(model=self.model, contents=contents,
                                                    config=t.GenerateContentConfig(**cfg))
        except Exception as e:
            if 'thinking' in str(e).lower() and 'thinking_config' in cfg:
                cfg.pop('thinking_config')   # model does not allow disabling thinking
                r = self.client.models.generate_content(model=self.model, contents=contents,
                                                        config=t.GenerateContentConfig(**cfg))
            else:
                raise
        um = r.usage_metadata
        tin = (getattr(um, 'prompt_token_count', 0) or 0) if um else 0
        tout = ((getattr(um, 'candidates_token_count', 0) or 0)
                + (getattr(um, 'thoughts_token_count', 0) or 0)) if um else 0
        return r.text or '', tin, tout


class MockClient(BaseClient):
    """Offline stand-in.  `responder(messages, images, stage) -> str`."""
    provider = 'mock'

    def __init__(self, model='mock', responder=None, **kw):
        super().__init__(model, **kw)
        self.responder = responder or (lambda m, i, s: '{"action": "chat", "reply": "mock"}')

    def _call(self, messages, images, json_mode, max_tokens, stage):
        out = self.responder(messages, images, stage)
        return out, sum(len(m['content']) for m in messages) // 4, len(out) // 4


class FallbackClient:
    """Tries each client in turn, so an overloaded free-tier model does not stall the robot."""

    def __init__(self, clients: list[BaseClient]):
        self.clients = clients
        self.provider, self.model = clients[0].provider, clients[0].model
        self.name = ' -> '.join(c.name for c in clients)

    def complete(self, *args, **kwargs) -> LLMResponse:
        errors = []
        for c in self.clients:
            try:
                return c.complete(*args, **kwargs)
            except RuntimeError as e:
                errors.append(str(e)[:200])
        raise RuntimeError('all models failed: ' + ' | '.join(errors))


PROVIDERS = {'openai': OpenAIClient, 'gemini': GeminiClient,
             'openai_compat': OpenAICompatClient, 'mock': MockClient}


def make_client(spec: dict, logger: CallLogger | None = None, pricing: dict | None = None) -> BaseClient:
    spec = dict(spec)
    cls = PROVIDERS[spec.pop('provider')]
    spec.pop('description', None)
    return cls(logger=logger, pricing=pricing, **spec)


_FENCE = re.compile(r'```(?:json)?\s*(.*?)```', re.S)


def extract_json(text: str):
    """Return the first JSON object/array found in `text` (tolerates code fences)."""
    if text is None:
        raise ValueError('empty response')
    s = text.strip()
    m = _FENCE.search(s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (('{', '}'), ('[', ']')):
        start = s.find(open_c)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(s)):
                c = s[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == '\\':
                        esc = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == open_c:
                    depth += 1
                elif c == close_c:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(s[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = s.find(open_c, start + 1)
    raise ValueError(f'no JSON object in response: {text[:120]!r}')
