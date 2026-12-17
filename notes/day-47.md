# Block A

## The M×N problem MCP solves.

Suppose a company allows its employees to use different AI applications (Cursor, ChatGPT, Gemini, etc – let's say M different tools) and then has a number of different systems that it would like the AI to access and use (like customer support ticketing system, code repositories etc – let's say N different tools); then they would need to maintain M x N integrations that map each AI tool with the internal tool that the AI can use. Every time a new AI tool is introduced within the company or a new internal tool needs to be made usable by AI, they would need to write integrations for all of the counter-parties on the other side. This isn't a scalable solution.

Instead, MCP proposes a standard that each internal tool can share and each AI tool can understand. A new AI tool deployed within the company just needs to connect to the MCP servers exposed by the N internal tools to be able to use them. A new internal tool deployed within the company just needs to publish its MCP server that is understandable by all of the AI tools used by the company because it is an established standard.

## Host, client, server.

The MCP architecture consists of 3 different actors:
- Host: The AI tool (eg: Cursor, ChatGPT, etc) that will be connecting to a MCP server to use an external tool
- Client: The connection from the AI tool to a specific external tool. If the AI tool is using multiple external tools, it will have multiple clients.
- Server: The server exposed by the external tool to allow AI tools to be able to use it. It can be a local server or one exposed over HTTP.

## Tools, resources, prompts.

The MCP standard defines 3 different types of interactions between the server and client:
- Tools: these are external tools calls we might already be familiar with. They expose identifiers for the tool call, JSON parameters and JSON reply structures.
- Resources: these are read-only resources available to be read from the external tool (eg: tickets, code repos, etc)
- Prompts: these are prompt templates that the server exposes where the client can fill in information (eg: get tickets for a particular customer)
Why a company would prefer an MCP server over a one-off wrapper.

## Why a company would prefer an MCP server over a one-off wrapper.

A once-off API wrapper might be fine for a fixed interaction between a single internal tool and a single AI client, but as soon as more tools and AI clients enter into the picture, companies would prefer to standardise interactions between them using the MCP standard.

# Output

```
tools: ['add']
result: meta=None content=[TextContent(type='text', text='7', annotations=None, meta=None)] structured_content={'result': 7} is_error=False result_type='complete'
```

# Notes

MCP problem it solves, in one sentence: It avoids MxN scalability problem between M AI tools and N internal tools that can be used by AI by standardising the interactions between them.
Three roles: Host, Client and Server
Three things a server offers: Tools, Resources and Prompts
add(3, 4) result: 7

What I still find shaky, in full sentences:
- This is fine for a toy MCP, but it would be interesting to see the MCP server exposed by a somewhat sophisticated "tool" (let's say something like Github or Microsoft Word).