LangGraph is a way to write an agent as a graph. Nodes are steps. Edges say what runs next.

My `ask_model` is already that graph, written as a for-loop.

Today I name the correspondence. I do not install LangGraph. The point is to be able to describe my loop in their words, and to know what the library would add.

# Notes

The five terms, one sentence each:
    - Node: An abstract encapsulation for a step that does work (eg: calling a model with a specific context and prompt)
    - Tool Node: A step where the only objective is to call a tool requested by the model and append the result
    - Edge: Next steps from one node to another to represent linear/precendence of operations in a workflow
    - Conditional Edge: Perform the next step only if a certain condition is satisfied
    - State: Keep the state of the workflow as a sort of global object which gets passed around the workflow
The conditional edge I already have:
    - In `rag/agent.py`, if I make a check like `if not response.tool_calls: break` that is a conditional edge on the response from the previous node.
    - In `rag/agent.py`, if I make a check like `for step in range(3):` that is a conditional edge on the number of iterations I want to include in the workflow.
    - In `rag/agent.py`, if I handle an exception from a node like `except Exception as e: reply = f"STOPPED..."` that is a conditional edge on the error raised by the node.
What I would gain from the library:
    - State persistence: Right now `rag/agent.py` just runs once and loses all state. LangGraph can give me the ability to save the state and continue the execution from a given state.
    - Human-in-the-loop: Sometimes, we still require human judgement and LangGraph can give a node where a human has to be involved in a particular decision of the workflow
    - Parallel Edges: Because our agent was running as a single python process, it cannot branch out into multiple edges in parallel (eg: perform multiple tool calls in parallel)
What I would not use it for:
    - Super simple workflows that don't require any of the "gains" like complex state management/persistence, no requirement for human judgement and simple workflows with limited tools/tool calls so that parallelism doesn't really add any performance benefit.

Installed LangGraph: no

What I still find shaky, in full sentences:
- Is LangChain the same? If these libraries are such simple abstractions why do I keep seeing them in all of the job posts etc? What would impress a hiring manager about my experience with these libraries?