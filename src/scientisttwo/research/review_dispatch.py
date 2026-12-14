"""Account isolated reviewer calls independently from the development campaign."""

import time

from ..models import AgentResult
from ..store import IntegrityError, canonical


def dispatcher(store, backend, budget):
    def ask(key, role, inputs, schema, *, validator=None):
        if len(canonical(inputs)) > 1_500_000:
            raise ValueError("Input exceeds this standalone job's context bound")
        request = {
            "role": role,
            "inputs": inputs,
            "model": backend.model,
            "schema": schema.model_json_schema(),
        }
        operation = "model/" + key + "/0"
        prior = budget.reserve(operation, "model", request)
        store.set("request/" + key, store.put_json(request, "peer-request"))
        if prior:
            if prior["status"] != "success":
                raise IntegrityError(
                    "Uncertain or failed model operation. No automatic redispatch."
                )
            result = AgentResult.model_validate(store.json(prior["result_ref"]))
        else:
            backend.timeout = min(600, budget.remaining())
            start = time.monotonic()
            result = backend.invoke(role, inputs, schema)
            if result.model != backend.model or result.synthetic != backend.synthetic:
                raise IntegrityError("Standalone model provenance changed")
            tokens = sum(result.usage.get(k, 0) for k in ("input_tokens", "output_tokens"))
            budget.finish(operation, "success", result, time.monotonic() - start, tokens)
        store.cache("live-agent/" + key, request, result)
        value = schema.model_validate(result.payload)
        if validator:
            validator(value)
        return value

    return ask
