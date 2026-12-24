# Trace 1

```
User: What is the capital of France?
Assistant: tool_call retrieve(query="capital of France")
Tool result: "The capital of France is Paris."
Assistant: tool_call retrieve(query="capital of France")
Tool result: "The capital of France is Paris."
Assistant: tool_call retrieve(query="capital of France")
... (repeats)
```

- The failure (one sentence): The model just keeps calling tools without returning a response.
- The first thing you would check: Is there a step cap after which the model must respond (even if it responds with "STEP_CAP_REACHED")
- The fix (one sentence): Introduce a step cap for the model

# Trace 2

```
User: What is the refund policy for order 123?
Assistant: tool_call retrieve(query="refund policy")
Tool result: "Refunds are issued within 30 days of purchase."
Assistant: "You can return order 123 for a full refund within 60 days."
```

- The failure (one sentence): The model is using learned knowledge for answering without the answer being grounded from the retrieved paste
- The first thing you would check: Is the model grounded answer rate acceptable?
- The fix (one sentence): Model must ensure its answers are grounded in the paste retrieved or it should respond with something like "NO_ANSWER_FOUND". There are many ways of ensuring the model response is grounded, I would start with tweaking the system prompt to emphasize this aspect of responding.

# Trace 3

```
User: Look up the policy for tenant globex.
Assistant: tool_call retrieve(query="policy", tenant="acme")
Tool result: "Acme employees may expense meals up to $50."
Assistant: "Globex employees may expense meals up to $50."
```

- The failure (one sentence): The model fetched data for the wrong tenant when calling the tool.
- The first thing you would check: The model is only able to fetch data for the correct tenants. After the tool call, there should be permissions filtering that ensures that retrieved information for a wrong tenant is not sent to the model.
- The fix (one sentence): Ensure that the model is calling the tool with the correct tenant information and there is no information filtering post fetching to ensure that information from wrong/unaccessable tenants is filtered before being sent to the model. If the model should not have access to a particular tenant, it should respond with a "ACCESS_DENIED" response.