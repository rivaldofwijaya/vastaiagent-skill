# Connect recipes

Throughout: `BASE_URL` is `http://<public-ip>:<external-port>/v1`, `MODEL` is the Hugging
Face repo id the server was launched with, and `OPENAI_API_KEY` is the generated endpoint key
from the protected deployment registry. `status.py connect <id>` checks the base URL and
served model but never prints the key; load that key from your protected secret store before
running a client. Replace the example address and model with the values from the deploy report
or the connection check.

**Every deployment here is plain HTTP.** The API key controls access; the traffic is not
encrypted. For confidentiality use the SSH tunnel at the end of this file.

## Environment variables (all three dialects)

The examples assume your secret manager exposes the endpoint key as
`VASTAI_ENDPOINT_API_KEY`. Do not replace that reference with a real key in this file.

POSIX shell (bash, zsh, Git Bash):

```
export OPENAI_BASE_URL="http://1.2.3.4:41234/v1"
export OPENAI_API_KEY="${VASTAI_ENDPOINT_API_KEY}"
export MODEL="meta-llama/Llama-3.1-8B-Instruct"
```

PowerShell:

```
$env:OPENAI_BASE_URL="http://1.2.3.4:41234/v1"
$env:OPENAI_API_KEY=$env:VASTAI_ENDPOINT_API_KEY
$env:MODEL="meta-llama/Llama-3.1-8B-Instruct"
```

cmd.exe:

```
set OPENAI_BASE_URL=http://1.2.3.4:41234/v1
set OPENAI_API_KEY=%VASTAI_ENDPOINT_API_KEY%
set MODEL=meta-llama/Llama-3.1-8B-Instruct
```

These set the variable for the current session only. Keep the endpoint key in the secret
mechanism; do not commit it to a config file.

## OpenAI Python

```python
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
)
response = client.chat.completions.create(
    model=os.environ["MODEL"],
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

## OpenAI JS

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.OPENAI_BASE_URL,
  apiKey: process.env.OPENAI_API_KEY,
});

const response = await client.chat.completions.create({
  model: process.env.MODEL,
  messages: [{ role: "user", content: "Hello" }],
});
console.log(response.choices[0].message.content);
```

## curl

POSIX shell:

```
curl "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

On PowerShell, `curl` is an alias for `Invoke-WebRequest`. Use `curl.exe` explicitly, or:

```
$baseUrl = [Environment]::GetEnvironmentVariable("OPENAI_BASE_URL")
$apiKey = [Environment]::GetEnvironmentVariable("OPENAI_API_KEY")
$model = [Environment]::GetEnvironmentVariable("MODEL")
Invoke-RestMethod -Uri "$baseUrl/chat/completions" -Method Post `
  -Headers @{Authorization="Bearer $apiKey"} -ContentType "application/json" `
  -Body (@{model=$model; messages=@(@{role="user"; content="Hello"})} | ConvertTo-Json -Compress)
```

## Cline / Roo Code (VS Code)

Settings → API Provider → **OpenAI Compatible**:

- Base URL: `http://1.2.3.4:41234/v1`
- API Key: the endpoint key supplied by your protected secret store
- Model ID: `meta-llama/Llama-3.1-8B-Instruct`

## Continue

`~/.continue/config.json`:

```json
{
  "models": [{
    "title": "vast.ai Llama 3.1 8B",
    "provider": "openai",
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "apiBase": "http://1.2.3.4:41234/v1",
    "apiKey": "${OPENAI_API_KEY}"
  }]
}
```

Use the editor's environment or secret substitution for `${OPENAI_API_KEY}`; do not commit a
literal token.

## Zed

`settings.json`:

```json
{
  "language_models": {
    "openai": {
      "api_url": "http://1.2.3.4:41234/v1",
      "available_models": [{
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 32768
      }]
    }
  }
}
```

The key goes in Zed's assistant panel when prompted, not in this file.

## Aider

POSIX shell:

```
aider --openai-api-base "$OPENAI_BASE_URL" \
      --openai-api-key "$OPENAI_API_KEY" \
      --model "openai/$MODEL"
```

The `openai/` prefix on the model name matters: it tells LiteLLM (which Aider uses inside)
to treat this as an OpenAI-compatible endpoint.

## LangChain

```python
import os

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    model=os.environ["MODEL"],
)
```

## OpenWebUI

Settings → Connections → OpenAI API:

- API Base URL: `http://1.2.3.4:41234/v1`
- API Key: supply the endpoint key from your protected secret store

If OpenWebUI runs in Docker on the same machine, the public IP still works; `localhost` will
not resolve to the vast.ai host from inside its container.

## LiteLLM proxy

`config.yaml`:

```yaml
model_list:
  - model_name: llama-3.1-8b
    litellm_params:
      model: openai/meta-llama/Llama-3.1-8B-Instruct
      api_base: http://1.2.3.4:41234/v1
      api_key: os.environ/OPENAI_API_KEY
```

```
litellm --config config.yaml --port 4000
```

## Anthropic-API clients (important caveat)

Some agent tools speak the **Anthropic Messages API**, not the OpenAI API. Pointing them at a
vLLM endpoint requires a translation layer — **ANTHROPIC_BASE_URL alone will not work**
against an OpenAI-compatible server; the request bodies are different shapes.

LiteLLM in Anthropic-compatible mode is the simplest option:

```yaml
model_list:
  - model_name: claude-3-5-sonnet-20241022
    litellm_params:
      model: openai/meta-llama/Llama-3.1-8B-Instruct
      api_base: http://1.2.3.4:41234/v1
      api_key: os.environ/OPENAI_API_KEY
```

```
litellm --config config.yaml --port 4000
```

Then point the Anthropic-API client at `http://localhost:4000` — LiteLLM serves `/v1/messages`
and translates in both directions. `claude-code-router` is an alternative that does the same
job.

## SSH tunnel (for confidentiality)

The mapped public port is plain HTTP and reachable from the internet. To keep traffic private,
tunnel it instead:

```
ssh -N -L 8000:localhost:8000 -p <ssh-port> root@1.2.3.4
```

The `-N` is intentional: this opens forwarding without a remote shell. Then use
`http://localhost:8000/v1` as the base URL and keep using the endpoint key through the
consumer's secret mechanism. The SSH port and host come from the vast.ai instance page.

The OpenSSH client ships with Windows 10 (build 1809) and later, so this command works
unchanged in PowerShell and cmd. On older Windows, install OpenSSH from Settings → Optional
Features, or use any SSH client that supports local port forwarding.
