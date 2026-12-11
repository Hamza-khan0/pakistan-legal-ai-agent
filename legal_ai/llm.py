"""The language model behind the case record, the specialist agents and the verifier.

Every stage after the evidence pipeline asks the model for one JSON object that follows a schema.
`ClaudeLLM` sends those requests to Claude through the Anthropic SDK. Anything with the same
`complete` method can stand in for it; the tests use a scripted one.

Credentials come from the environment: `ant auth login`, or `ANTHROPIC_API_KEY`. No key is read
from, or written to, this repository.
"""
import json
import os

MODEL = os.environ.get("LEGAL_AI_LLM", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


NO_CREDENTIALS = ("No Anthropic sign-in was found. Run `ant auth login`, or set ANTHROPIC_API_KEY, and try again. "
                  "Nothing in this repository stores a key.")


class LLMError(RuntimeError):
    """The model could not be reached, declined, or returned something unusable."""


def obj(**properties):
    """A JSON-schema object with every property required and no others allowed."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array(items):
    return {"type": "array", "items": items}


def text(description=None):
    return {"type": "string", "description": description} if description else {"type": "string"}


def choice(*values):
    return {"type": "string", "enum": list(values)}


class ClaudeLLM:
    """Claude through the Messages API, with structured JSON output.

    `fallbacks` asks the API to rerun a request on another Claude model when the first declines it
    for safety reasons, so one declined step does not stop a whole case. The shared context of a case
    (its record and evidence) is marked for prompt caching, because every agent reads the same text.
    """

    def __init__(self, model=MODEL, effort="high", client=None, fallbacks=True, max_tokens=32000):
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise LLMError("Install the Anthropic SDK: pip install -U anthropic") from None
            import inspect
            from anthropic.resources.beta.messages import Messages
            if not hasattr(Messages, "stream") or "fallbacks" not in inspect.signature(Messages.stream).parameters:
                raise LLMError(f"The Anthropic SDK here is {anthropic.__version__}, too old for this system. "
                               "Install the current one: pip install -U anthropic") from None
            client = anthropic.Anthropic()
            if not (client.api_key or client.auth_token or getattr(client, "credentials", None)):
                raise LLMError(NO_CREDENTIALS)
        self.client, self.model, self.effort = client, model, effort
        self.fallbacks, self.max_tokens = fallbacks, max_tokens
        self.usage = {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}

    def complete(self, name, system, context, task, schema, effort=None):
        """One JSON object following `schema`. `system` holds the standing rules, `context` the case
        material shared by every agent, and `task` what this step must produce."""
        import anthropic
        request = {
            "model": self.model, "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system},
                       {"type": "text", "text": context, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": task}],
            "output_config": {"effort": effort or self.effort, "format": {"type": "json_schema", "schema": schema}},
        }
        messages = self.client.messages
        if self.fallbacks:
            messages = self.client.beta.messages
            request.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            with messages.stream(**request) as stream:
                message = stream.get_final_message()
        except TypeError as error:
            if "authentication method" not in str(error):
                raise
            raise LLMError(NO_CREDENTIALS) from None
        except anthropic.AuthenticationError:
            raise LLMError("Anthropic rejected the sign-in. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None
        except anthropic.RateLimitError:
            raise LLMError(f"Rate limited during {name}, after the SDK's retries. Try again later.") from None
        except anthropic.APIStatusError as error:
            raise LLMError(f"The API returned {error.status_code} during {name}: {error.message}") from None
        except anthropic.APIConnectionError:
            raise LLMError(f"Could not reach the Anthropic API during {name}.") from None
        usage = message.usage
        self.usage["calls"] += 1
        self.usage["input_tokens"] += usage.input_tokens or 0
        self.usage["cached_input_tokens"] += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.usage["output_tokens"] += usage.output_tokens or 0
        if message.stop_reason == "refusal":
            raise LLMError(f"The model declined the {name} step.")
        if message.stop_reason == "max_tokens":
            raise LLMError(f"The {name} step ran out of output room ({self.max_tokens} tokens).")
        reply = next((block.text for block in message.content if block.type == "text"), None)
        if reply is None:
            raise LLMError(f"The {name} step returned no text.")
        try:
            return json.loads(reply)
        except json.JSONDecodeError:
            raise LLMError(f"The {name} step did not return JSON.") from None
