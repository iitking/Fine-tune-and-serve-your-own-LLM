"""
Locust Load Testing Suite
Simulates concurrent user load against the OpenAI-compatible LLM Gateway.
Benchmarks:
- Request throughput (req/sec)
- Latency percentiles (p50, p90, p95, p99)
- Streaming vs non-streaming TTFT and throughput
- Failure / Rate-limit tolerance
"""

import os
import json
import random
from locust import HttpUser, task, between

SAMPLE_PROMPTS = [
    "Extract the person's name, email, and company from: Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist at BioTech Innovations.",
    "Parse the financial log: TRX-984210: Payment of 250.00 USD to 'OpenAI Inc' was completed with status SETTLED.",
    "Classify system incident: ALERT [CRITICAL]: Service 'payment-gateway' threw error ERR_CONNECTION_TIMEOUT. Suspicion: database lock contention.",
    "Parse shipment notification: Shipment notification for Marcus Chen: Order ID ORD-49210 containing GPU Server Node. Amount paid: $1299.99. Tracking status is IN_TRANSIT."
]

API_KEY = os.getenv("VALID_API_KEY", "sk-prod-supersecretkey123")


class LLMClientUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self):
        self.headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

    @task(3)
    def non_streaming_chat(self):
        """Simulates standard batch inference."""
        prompt = random.choice(SAMPLE_PROMPTS)
        payload = {
            "model": "my-llm",
            "messages": [
                {"role": "system", "content": "Extract structured JSON from the text."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 256,
            "stream": False
        }
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited (429)")
            else:
                response.failure(f"HTTP Error {response.status_code}: {response.text}")

    @task(2)
    def streaming_chat(self):
        """Simulates streaming token consumption."""
        prompt = random.choice(SAMPLE_PROMPTS)
        payload = {
            "model": "my-llm",
            "messages": [
                {"role": "system", "content": "Extract structured JSON from the text."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 256,
            "stream": True
        }
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            stream=True,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                # Consume stream
                for line in response.iter_lines():
                    pass
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited (429)")
            else:
                response.failure(f"Streaming error {response.status_code}")

    @task(1)
    def check_health_and_models(self):
        """Lightweight monitoring endpoint check."""
        self.client.get("/health", headers=self.headers)
        self.client.get("/v1/models", headers=self.headers)
