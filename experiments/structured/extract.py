import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from prompting.client import complete

SYSTEM_PROMPT = "Return JSON"
USER_PROMPT = "Invoice from Acme Corp dated 12 March 2026 for 1,250.00 USD. Thanks!"

JSON_SCHEMA = {
  "type": "object",
  "properties": {
    "vendor": {"type": "string"},
    "amount": {"type": "number"},
    "currency": {"type": "string", "enum": ["USD", "EUR", "INR"]},
    "date": {"type": "string"}
  },
  "required": ["vendor", "amount", "currency", "date"],
  "additionalProperties": False
}

print('No response format:')
print(complete(SYSTEM_PROMPT, USER_PROMPT))
print('JSON Mode:')
print(complete(SYSTEM_PROMPT, USER_PROMPT, {"type": "json_object"}))
print('JSON Schema:')
print(complete(SYSTEM_PROMPT, USER_PROMPT, {"type": "json_schema", "json_schema": {"name": "vendor_invoice", "schema": JSON_SCHEMA}}))
