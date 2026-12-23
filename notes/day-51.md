# Block A - Structured JSON outputs

## What JSON mode guarantees and what it does not.

Most AI model providers support a JSON mode where the model output is valid JSON. However, there is no guarantee this JSON response adheres to any particular schema or structure.

## What structured outputs (or strict schema mode) add on top of JSON mode.

AI model providers then introduced a new structured output (or strict schema mode) on top of JSON mode which supports providing it with a JSON schema and the provider will ensure the output will adhere to this schema without the caller having to do any post processing on the response. The provider response can still result in a failure so the caller must check for this condition.

## When you would use structured outputs versus a tool call.

When the caller wants the response to adhere to a particular JSON schema and wants to avoid processing the model response, they can use structured outputs. This makes it easy for the caller to pass on valid responses to other tools/services as part of a data processing pipeline for example.

# Outputs

````
$ uv run python extract.py
No response format:
```json
{
  "vendor": "Acme Corp",
  "date": "2026-03-12",
  "amount": 1250.00,
  "currency": "USD",
  "description": "Invoice"
}
```
JSON Mode:
{"company":"Acme Corp","date":"2026-03-12","amount":1250.00,"currency":"USD"}
JSON Schema:
{"vendor":"Acme Corp","amount":1250,"currency":"USD","date":"2026-03-12"}
````

# Notes

JSON-mode (or prompt) matched schema: no
Structured / tool-schema matched schema: yes
One sentence on the difference: In a successful response scenario, with JSON mode, you only get a valid JSON response whereas with json schema (or structured output mode), you ensure you get JSON that complies with the JSON schema you included in the request.

What I still find shaky, in full sentences:
- Nothing

