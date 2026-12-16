"""The language models behind the agents. Which model each agent uses is set in .env.

    LEGAL_AI_LLM=anthropic:claude-opus-5-5          every agent, unless it has its own line
    LEGAL_AI_LLM_VERIFIER=openai:gpt-5.1            one agent's own model (see ROLES for the names)
    LEGAL_AI_LLM_EFFORT=high                        reasoning effort, where the provider has the setting
    ANTHROPIC_API_KEY=...                           the provider's key, under the provider's usual name

Models are opened through LangChain's `init_chat_model`, so a model is named `provider:model` and
any provider with a LangChain package can be used. Each agent is a LangChain chain: a prompt, then a
model that must answer with one JSON object following the agent's schema.

`Models` is the only class here that talks to a provider. The tests replace it with a scripted one.
"""
import os
import re
import threading

from jsonschema import Draft202012Validator
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from . import config        # loads .env

ROLES = ("record", "manager", "research", "analysis", "strategy", "opposing", "procedure", "drafter", "verifier")
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google_genai": "GOOGLE_API_KEY",
        "groq": "GROQ_API_KEY", "mistralai": "MISTRAL_API_KEY"}
EFFORT = {"anthropic", "openai"}        # providers whose LangChain class takes reasoning_effort

# The rules and the case come first and are the same for every agent on a case, so a provider that
# caches prompts can reuse them. The task is the only part that differs.
PROMPT = ChatPromptTemplate.from_messages([("system", "{rules}\n\n{context}"), ("human", "{task}")])


class LLMError(RuntimeError):
    """A model is not configured, could not be reached, declined, or returned something unusable."""


def obj(**properties):
    """A JSON-schema object with every property required and no others allowed."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array(items):
    return {"type": "array", "items": items}


def text(description=None):
    return {"type": "string", "description": description} if description else {"type": "string"}


def choice(*values):
    return {"type": "string", "enum": list(values)}


class Models:
    """The chat model for each role, as named in the environment (which .env fills in)."""

    def __init__(self, env=None, *, meter=None):
        self.meter = meter
        env = os.environ if env is None else env
        default = (env.get("LEGAL_AI_LLM") or "").strip()
        self.names = {role: (env.get(f"LEGAL_AI_LLM_{role.upper()}") or "").strip() or default for role in ROLES}
        if not all(self.names.values()):
            raise LLMError(f"No model is named. Add a line such as LEGAL_AI_LLM=anthropic:claude-opus-5-5 to {config.ENV_FILE} "
                           "(copy .env.example to start).")
        for name in sorted(set(self.names.values())):
            provider = name.partition(":")[0] if ":" in name else None
            if not provider:
                raise LLMError(f"Write the model as provider:model, for example anthropic:{name}. Found {name!r}.")
            key = KEYS.get(provider)
            if key and not (env.get(key) or "").strip():
                raise LLMError(f"{name} needs {key}. Add it to {config.ENV_FILE}.")
        self.effort = (env.get("LEGAL_AI_LLM_EFFORT") or "").strip() or None
        self.max_tokens = int(env.get("LEGAL_AI_LLM_MAX_TOKENS") or 32000)
        self.method = (env.get("LEGAL_AI_LLM_STRUCTURED") or "json_schema").strip()
        self.usage = {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        self._chat, self._lock = {}, threading.Lock()

    def chat(self, role):
        """The LangChain chat model for a role. Roles that name the same model share one."""
        name = self.names[role]
        with self._lock:
            if name not in self._chat:
                from langchain.chat_models import init_chat_model
                options = {"max_tokens": self.max_tokens}
                if self.meter:
                    options.update(max_retries=0, timeout=240)
                if self.effort and name.partition(":")[0] in EFFORT:
                    options["reasoning_effort"] = self.effort
                try:
                    self._chat[name] = init_chat_model(name, **options)
                except ImportError as error:
                    raise LLMError(f"{name} needs a LangChain package that is not installed: {error}") from None
                except Exception as error:
                    raise LLMError(f"Could not open {name}: {error}. If the provider's LangChain package is old, run from the "
                                   "project's .venv or update the package (see docs/system.md).") from None
            return self._chat[name]

    def structured(self, role, label, schema):
        """A runnable from prompt messages to one JSON object following `schema`."""
        chat = self.chat(role)
        claude = chat._llm_type == "anthropic-chat"
        title = re.sub(r"\W+", "_", label).strip("_")
        try:
            model = chat.with_structured_output({"title": title, **schema}, method=self.method, include_raw=True)
        except Exception as error:
            raise LLMError(f"{self.names[role]} cannot return {self.method} output for the {label}: {error}. "
                           "Set LEGAL_AI_LLM_STRUCTURED=function_calling in .env, or use another model.") from None

        def run(prompt, config):
            messages = prompt.to_messages()
            if claude:      # mark the shared rules and case for Anthropic's prompt cache
                messages[0] = SystemMessage(content=[{"type": "text", "text": messages[0].content,
                                                      "cache_control": {"type": "ephemeral"}}])
            try:
                if self.meter:
                    reply = self.meter.invoke(lambda: model.invoke(messages, config), self.max_tokens)
                else:
                    reply = model.invoke(messages, config)
            except Exception as error:
                raise LLMError(f"The {label} step failed on {self.names[role]}: {type(error).__name__}: {error}") from None
            raw = reply["raw"]
            used = getattr(raw, "usage_metadata", None) or {}
            with self._lock:
                self.usage["calls"] += 1
                self.usage["input_tokens"] += used.get("input_tokens", 0)
                self.usage["output_tokens"] += used.get("output_tokens", 0)
                self.usage["cached_input_tokens"] += (used.get("input_token_details") or {}).get("cache_read", 0) or 0
            details = getattr(raw, "response_metadata", None) or {}
            stopped = details.get("stop_reason") or details.get("finish_reason")
            if stopped in ("refusal", "content_filter"):
                raise LLMError(f"{self.names[role]} declined the {label} step.")
            if stopped in ("max_tokens", "length"):
                raise LLMError(f"The {label} step ran out of output room ({self.max_tokens} tokens). "
                               "Raise LEGAL_AI_LLM_MAX_TOKENS in .env.")
            if not isinstance(reply["parsed"], dict):
                raise LLMError(f"The {label} step did not return the JSON it was asked for"
                               + (f": {reply['parsing_error']}" if reply.get("parsing_error") else "."))
            return reply["parsed"]

        return RunnableLambda(run, name=label)

    def describe(self):
        return {"models": dict(self.names), "effort": self.effort, "usage": dict(self.usage)}


def agent(models, role, label, rules, schema):
    """A LangChain chain for one agent. Call it with {"context": ..., "task": ...}; it returns a dict."""
    validator = Draft202012Validator(schema)

    def validate(reply):
        error = next(validator.iter_errors(reply), None)
        if error:
            raise LLMError(f"Invalid {label} response at {error.json_path} ({error.validator}).")
        return reply

    chain = PROMPT.partial(rules=rules) | models.structured(role, label, schema) | RunnableLambda(validate)
    return chain.with_config(run_name=label)


def ask(chain, context, task):
    return chain.invoke({"context": context, "task": task})
