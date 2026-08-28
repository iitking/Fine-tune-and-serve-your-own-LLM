"""
Interactive Demo Application
Provides a modern, lightweight Web Chat Interface featuring:
- Real-time Server-Sent Events (SSE) streaming
- Model selection (Base, SFT Fine-Tuned, DPO Aligned, AWQ Quantized)
- Performance metrics panel (TTFT, Total Latency, Generation Speed)
- Built-in 👍 / 👎 Feedback submission that sends ratings to the Gateway's /feedback endpoint
"""

import os
import time
import json
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="LLM Chat & Feedback Demo", version="1.0.0")

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8080")
API_KEY = os.getenv("API_KEY", "sk-prod-supersecretkey123")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Fine-Tuned LLM Playground & Evaluation</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0d1117;
      --card-bg: #161b22;
      --border: #30363d;
      --accent: #58a6ff;
      --accent-hover: #1f6feb;
      --success: #238636;
      --danger: #da3633;
      --text: #c9d1d9;
      --text-muted: #8b949e;
      --text-bright: #ffffff;
      --code-bg: #090d13;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    header {
      background: var(--card-bg);
      border-bottom: 1px solid var(--border);
      padding: 1rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    header h1 {
      font-size: 1.25rem;
      font-weight: 700;
      color: var(--text-bright);
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .badge {
      font-size: 0.75rem;
      padding: 0.2rem 0.5rem;
      border-radius: 12px;
      background: rgba(88, 166, 255, 0.15);
      color: var(--accent);
      border: 1px solid rgba(88, 166, 255, 0.3);
    }
    main {
      flex: 1;
      display: flex;
      overflow: hidden;
    }
    .sidebar {
      width: 320px;
      background: var(--card-bg);
      border-right: 1px solid var(--border);
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
    .sidebar label {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--text-bright);
      display: block;
      margin-bottom: 0.4rem;
    }
    .sidebar select, .sidebar input, .sidebar textarea {
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text);
      padding: 0.5rem;
      font-family: inherit;
      font-size: 0.85rem;
    }
    .chat-container {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: var(--bg);
    }
    .messages-area {
      flex: 1;
      overflow-y: auto;
      padding: 2rem;
      display: flex;
      flex-direction: column;
      gap: 1.5rem;
    }
    .message {
      max-width: 800px;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }
    .message.user {
      align-self: flex-end;
    }
    .message.assistant {
      align-self: flex-start;
      width: 100%;
    }
    .message-bubble {
      padding: 1rem 1.25rem;
      border-radius: 8px;
      font-size: 0.95rem;
      line-height: 1.5;
    }
    .message.user .message-bubble {
      background: var(--accent-hover);
      color: #fff;
    }
    .message.assistant .message-bubble {
      background: var(--card-bg);
      border: 1px solid var(--border);
    }
    pre {
      font-family: 'JetBrains Mono', monospace;
      background: var(--code-bg);
      padding: 1rem;
      border-radius: 6px;
      overflow-x: auto;
      color: #79c0ff;
      border: 1px solid var(--border);
      font-size: 0.85rem;
    }
    .metrics-bar {
      display: flex;
      gap: 1rem;
      font-size: 0.75rem;
      color: var(--text-muted);
      margin-top: 0.4rem;
      padding-left: 0.5rem;
    }
    .feedback-actions {
      display: flex;
      gap: 0.5rem;
      align-items: center;
      margin-top: 0.5rem;
    }
    .btn-feedback {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 0.25rem 0.6rem;
      border-radius: 4px;
      cursor: pointer;
      font-size: 0.85rem;
      transition: all 0.2s;
    }
    .btn-feedback:hover {
      background: rgba(255, 255, 255, 0.05);
      color: var(--text-bright);
    }
    .btn-feedback.active-good {
      border-color: var(--success);
      color: var(--success);
      background: rgba(35, 134, 54, 0.15);
    }
    .btn-feedback.active-bad {
      border-color: var(--danger);
      color: var(--danger);
      background: rgba(218, 54, 51, 0.15);
    }
    .input-bar {
      padding: 1.25rem 2rem;
      background: var(--card-bg);
      border-top: 1px solid var(--border);
      display: flex;
      gap: 1rem;
    }
    .input-bar textarea {
      flex: 1;
      height: 60px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text-bright);
      padding: 0.75rem;
      font-family: inherit;
      resize: none;
      font-size: 0.95rem;
    }
    .input-bar button {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 0 1.5rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    .input-bar button:hover {
      background: var(--accent-hover);
    }
    .quick-examples {
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }
    .example-btn {
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 0.5rem;
      border-radius: 4px;
      font-size: 0.75rem;
      text-align: left;
      cursor: pointer;
    }
    .example-btn:hover {
      border-color: var(--accent);
      color: var(--text-bright);
    }
  </style>
</head>
<body>
  <header>
    <h1>🧠 Fine-Tuned Model Playground <span class="badge">OpenAI-Compatible</span></h1>
    <div>
      <span style="font-size: 0.85rem; color: var(--text-muted);">Gateway: <code>http://localhost:8080</code></span>
    </div>
  </header>

  <main>
    <div class="sidebar">
      <div>
        <label>Model Variant</label>
        <select id="model-select">
          <option value="my-llm">my-llm (SFT + DPO Aligned)</option>
          <option value="base-model">base-model (Qwen2.5-3B)</option>
          <option value="awq-quantized">awq-quantized (4-Bit AWQ)</option>
        </select>
      </div>

      <div>
        <label>System Prompt</label>
        <textarea id="system-prompt" rows="3">You are an expert structured extraction engine. Return ONLY valid JSON.</textarea>
      </div>

      <div>
        <label>Temperature (<span id="temp-val">0.2</span>)</label>
        <input type="range" id="temp-slider" min="0" max="1" step="0.05" value="0.2" oninput="document.getElementById('temp-val').innerText = this.value">
      </div>

      <div class="quick-examples">
        <label>Quick Test Prompts</label>
        <button class="example-btn" onclick="setPrompt(1)">👤 Extract User Profile from Biography</button>
        <button class="example-btn" onclick="setPrompt(2)">💳 Audit Payment Settlement Log</button>
        <button class="example-btn" onclick="setPrompt(3)">🚨 Triage Critical Incident Alert</button>
      </div>
    </div>

    <div class="chat-container">
      <div class="messages-area" id="messages">
        <div class="message assistant">
          <div class="message-bubble">
            👋 Welcome to the Fine-Tuned LLM Playground. Select an example on the left or type your prompt below to test real-time structured inference.
          </div>
        </div>
      </div>

      <div class="input-bar">
        <textarea id="user-input" placeholder="Enter instructions or raw text to extract JSON..."></textarea>
        <button id="send-btn" onclick="sendPrompt()">Generate</button>
      </div>
    </div>
  </main>

  <script>
    const EXAMPLES = {
      1: "Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist at BioTech Innovations.",
      2: "TRX-984210: Payment of 250.00 USD to 'OpenAI Inc' was completed with status SETTLED.",
      3: "ALERT [CRITICAL]: Service 'payment-gateway' threw error ERR_CONNECTION_TIMEOUT. Suspicion: database lock contention."
    };

    function setPrompt(num) {
      document.getElementById("user-input").value = EXAMPLES[num];
    }

    async function sendPrompt() {
      const inputEl = document.getElementById("user-input");
      const text = inputEl.value.trim();
      if (!text) return;
      inputEl.value = "";

      const msgArea = document.getElementById("messages");

      // Append User message
      const userDiv = document.createElement("div");
      userDiv.className = "message user";
      userDiv.innerHTML = `<div class="message-bubble">${text}</div>`;
      msgArea.appendChild(userDiv);

      // Append Assistant placeholder
      const reqId = "req-" + Math.random().toString(36).substr(2, 9);
      const asstDiv = document.createElement("div");
      asstDiv.className = "message assistant";
      asstDiv.innerHTML = `
        <div class="message-bubble">
          <pre><code id="code-${reqId}">Streaming response...</code></pre>
          <div class="metrics-bar" id="metrics-${reqId}">
            <span>⏱️ Latency: measuring...</span>
          </div>
          <div class="feedback-actions">
            <span style="font-size: 0.75rem; color: var(--text-muted);">Rate output:</span>
            <button class="btn-feedback" id="btn-up-${reqId}" onclick="submitFeedback('${reqId}', 1)">👍 Helpful</button>
            <button class="btn-feedback" id="btn-down-${reqId}" onclick="submitFeedback('${reqId}', -1)">👎 Inaccurate</button>
          </div>
        </div>
      `;
      msgArea.appendChild(asstDiv);
      msgArea.scrollTop = msgArea.scrollHeight;

      const model = document.getElementById("model-select").value;
      const systemPrompt = document.getElementById("system-prompt").value;
      const temperature = parseFloat(document.getElementById("temp-slider").value);

      const payload = {
        model: model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: text }
        ],
        temperature: temperature,
        max_tokens: 512,
        stream: true
      };

      const startTime = performance.now();
      let firstTokenTime = null;
      let accumulatedText = "";
      const codeEl = document.getElementById(`code-${reqId}`);
      const metricsEl = document.getElementById(`metrics-${reqId}`);

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        codeEl.innerText = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          const chunkStr = decoder.decode(value);
          const lines = chunkStr.split("\\n");

          for (const line of lines) {
            if (line.startsWith("data: ")) {
              const dataPayload = line.slice(6).trim();
              if (dataPayload === "[DONE]") break;
              try {
                const parsed = JSON.parse(dataPayload);
                const delta = parsed.choices[0]?.delta?.content || "";
                if (delta) {
                  if (firstTokenTime === null) {
                    firstTokenTime = performance.now();
                  }
                  accumulatedText += delta;
                  codeEl.innerText = accumulatedText;
                  msgArea.scrollTop = msgArea.scrollHeight;
                }
              } catch (e) {}
            }
          }
        }

        const totalTimeMs = performance.now() - startTime;
        const ttftMs = firstTokenTime ? (firstTokenTime - startTime) : totalTimeMs;
        const tokenEstimate = accumulatedText.split(/\\s+/).length;
        const tokensSec = (tokenEstimate / (totalTimeMs / 1000)).toFixed(1);

        metricsEl.innerHTML = `
          <span>⚡ TTFT: <strong>${Math.round(ttftMs)} ms</strong></span>
          <span>⏱️ Total: <strong>${Math.round(totalTimeMs)} ms</strong></span>
          <span>🚀 Speed: <strong>${tokensSec} tokens/s</strong></span>
        `;
        window[`resp_${reqId}`] = { prompt: text, response: accumulatedText };

      } catch (err) {
        codeEl.innerText = "Error: " + err.message;
      }
    }

    async function submitFeedback(reqId, rating) {
      const data = window[`resp_${reqId}`] || {};
      const btnUp = document.getElementById(`btn-up-${reqId}`);
      const btnDown = document.getElementById(`btn-down-${reqId}`);

      if (rating === 1) {
        btnUp.className = "btn-feedback active-good";
        btnDown.className = "btn-feedback";
      } else {
        btnDown.className = "btn-feedback active-bad";
        btnUp.className = "btn-feedback";
      }

      await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: reqId,
          prompt: data.prompt,
          response: data.response,
          rating: rating
        })
      });
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_TEMPLATE


@app.post("/api/chat")
async def proxy_chat(req: Request):
    """Proxies the request to the API Gateway with streaming SSE."""
    import httpx
    body = await req.json()
    client = httpx.AsyncClient(timeout=60.0)

    try:
        gateway_req = client.build_request(
            "POST",
            f"{GATEWAY_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=body
        )
        upstream_resp = await client.send(gateway_req, stream=True)

        async def stream_forwarder():
            async for chunk in upstream_resp.aiter_raw():
                yield chunk
            await upstream_resp.aclose()
            await client.aclose()

        from fastapi.responses import StreamingResponse
        return StreamingResponse(stream_forwarder(), media_type="text/event-stream")
    except Exception as e:
        await client.aclose()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/feedback")
async def proxy_feedback(req: Request):
    """Forwards feedback to Gateway /feedback endpoint."""
    import httpx
    body = await req.json()
    async with httpx.AsyncClient(timeout=10.0) as client:
        res = await client.post(
            f"{GATEWAY_URL}/feedback",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=body
        )
        return JSONResponse(status_code=res.status_code, content=res.json())


def run_demo(port: int = 7860):
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    run_demo()
