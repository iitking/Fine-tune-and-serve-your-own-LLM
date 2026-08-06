"""
Synthetic Data Generation Module
Generates high-quality instruction-response pairs (SFT) and preference pairs (DPO)
using a Teacher LLM (OpenAI/compatible API) or a high-quality offline rule/template engine.
"""

import os
import json
import random
import argparse
import logging
from typing import List, Dict, Any, Optional
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


DOMAINS = [
    {
        "category": "user_profile_extraction",
        "instruction": "Extract user details (name, email, age, role, skills) into valid JSON format.",
        "templates": [
            "Meet {name}, a {age}-year-old {role} reachable at {email}. They are skilled in {skills}.",
            "Employee record: {name} ({email}) works as a {role}. Age: {age}. Core competencies include {skills}.",
            "{name} joined our team as a {role} at age {age}. Contact: {email}. Proficient with {skills}."
        ],
        "schema_keys": ["name", "email", "age", "role", "skills"]
    },
    {
        "category": "financial_transaction_audit",
        "instruction": "Parse the financial log and output a JSON object with transaction_id, amount, currency, status, and merchant.",
        "templates": [
            "TRX-{tx_id}: Payment of {amount} {currency} to '{merchant}' was completed with status {status}.",
            "Card auth event: Merchant={merchant}, tx_ref=TXN_{tx_id}, sum={amount} {currency}, final_state={status}.",
            "Billing alert: charge ID #{tx_id} for {amount} {currency} at {merchant} marked as {status}."
        ],
        "schema_keys": ["transaction_id", "amount", "currency", "status", "merchant"]
    },
    {
        "category": "incident_log_triage",
        "instruction": "Classify the system event and extract incident details (service, severity, error_code, root_cause_hint) as JSON.",
        "templates": [
            "ALERT [{severity}]: Service '{service}' threw error {err_code}. Suspicion: {cause}.",
            "CRITICAL EVENT in {service}: code={err_code}, priority={severity}. Preliminary assessment points to {cause}.",
            "System telemetry: {service} entered state {severity} after encountering {err_code}. Possible trigger: {cause}."
        ],
        "schema_keys": ["service", "severity", "error_code", "root_cause_hint"]
    },
    {
        "category": "e_commerce_order_processing",
        "instruction": "Extract order details including order_id, customer, items, total_usd, and shipping_status into JSON.",
        "templates": [
            "Order #{order_id} placed by {customer} for items {items}. Total bill: ${total_usd}. Status: {status}.",
            "Shipment notification for {customer}: Order ID {order_id} containing {items}. Amount paid: ${total_usd}. Tracking status is {status}."
        ],
        "schema_keys": ["order_id", "customer", "items", "total_usd", "shipping_status"]
    }
]

NAMES = ["Aarav Sharma", "Priya Patel", "Marcus Chen", "Elena Rostova", "Kwame Mensah", "Sofia Rodriguez", "John Doe", "Aisha Khan"]
ROLES = ["Senior Backend Engineer", "Lead Data Scientist", "DevOps Specialist", "Product Architect", "Security Analyst"]
SKILLS = [
    ["Python", "FastAPI", "Kubernetes"],
    ["PyTorch", "vLLM", "Distributed Training"],
    ["TypeScript", "React", "GraphQL"],
    ["Go", "gRPC", "Docker", "Prometheus"],
    ["SQL", "PostgreSQL", "Data Warehousing"]
]
SERVICES = ["auth-service", "payment-gateway", "inference-worker", "cache-cluster", "database-primary"]
SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
ERRORS = ["ERR_CONNECTION_TIMEOUT", "ERR_OUT_OF_MEMORY", "ERR_INVALID_TOKEN", "ERR_RATE_LIMIT_EXCEEDED"]
CAUSES = ["database lock contention", "GPU VRAM spike", "expired JWT signature", "upstream API throttling"]
MERCHANTS = ["Amazon Cloud", "OpenAI Inc", "Stripe Billing", "GitHub Enterprise", "Datadog", "RunPod GPU"]


def generate_synthetic_record_offline(idx: int) -> Dict[str, Any]:
    """Generates a structured, synthetically varied instruction-response pair."""
    domain = random.choice(DOMAINS)
    cat = domain["category"]
    instruction = domain["instruction"]
    template = random.choice(domain["templates"])

    if cat == "user_profile_extraction":
        name = random.choice(NAMES)
        email = f"{name.lower().replace(' ', '.')}@example.com"
        age = random.randint(24, 52)
        role = random.choice(ROLES)
        skills = random.choice(SKILLS)
        input_text = template.format(name=name, age=age, role=role, email=email, skills=", ".join(skills))
        data_obj = {"name": name, "email": email, "age": age, "role": role, "skills": skills}

    elif cat == "financial_transaction_audit":
        tx_id = f"{random.randint(100000, 999999)}"
        amount = round(random.uniform(12.50, 4800.00), 2)
        currency = random.choice(["USD", "EUR", "INR", "GBP"])
        merchant = random.choice(MERCHANTS)
        status = random.choice(["SUCCESS", "SETTLED", "FLAGGED_REVIEW", "DECLINED"])
        input_text = template.format(tx_id=tx_id, amount=amount, currency=currency, merchant=merchant, status=status)
        data_obj = {"transaction_id": f"TXN-{tx_id}", "amount": amount, "currency": currency, "status": status, "merchant": merchant}

    elif cat == "incident_log_triage":
        service = random.choice(SERVICES)
        severity = random.choice(SEVERITIES)
        err_code = random.choice(ERRORS)
        cause = random.choice(CAUSES)
        input_text = template.format(service=service, severity=severity, err_code=err_code, cause=cause)
        data_obj = {"service": service, "severity": severity, "error_code": err_code, "root_cause_hint": cause}

    else:
        order_id = f"ORD-{random.randint(20000, 99999)}"
        customer = random.choice(NAMES)
        items = random.choice([["Mechanical Keyboard", "USB-C Hub"], ["GPU Server Node"], ["Noise Canceling Headphones"]])
        total = round(random.uniform(49.99, 1299.99), 2)
        status = random.choice(["IN_TRANSIT", "DELIVERED", "PROCESSING", "CUSTOMS_HOLD"])
        input_text = template.format(order_id=order_id, customer=customer, items=", ".join(items), total_usd=total, status=status)
        data_obj = {"order_id": order_id, "customer": customer, "items": items, "total_usd": total, "shipping_status": status}

    output_json = json.dumps(data_obj, indent=2)

    return {
        "id": f"syn-{idx:05d}",
        "category": cat,
        "instruction": instruction,
        "input": input_text,
        "output": output_json
    }


def generate_dpo_pair(sft_record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Creates a preference pair (prompt, chosen, rejected) for DPO alignment.
    Chosen: Correct, valid, clean JSON with exact schema.
    Rejected: Hallucinated / malformed JSON or conversational filler that breaks parser.
    """
    prompt = f"{sft_record['instruction']}\n\nContext:\n{sft_record['input']}"
    chosen = sft_record['output']

    # Create realistic rejected response (common failure mode of small models)
    failure_type = random.choice(["conversational_chatter", "malformed_json", "missing_field"])
    if failure_type == "conversational_chatter":
        rejected = f"Sure! Here is the JSON data you requested from the context:\n```json\n{chosen}\n```\nHope that helps! Let me know if you need anything else."
    elif failure_type == "malformed_json":
        # Missing closing brace or trailing comma
        rejected = chosen.rstrip("}") + ',\n  "extra_comment": "Parsing in progress"'
    else:
        # Drops required fields
        rejected = json.dumps({"status": "unknown", "partial_result": True})

    return {
        "id": sft_record["id"],
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected
    }


def run_synthetic_pipeline(num_samples: int, output_dir: str):
    """Generates synthetic dataset and DPO pairs."""
    os.makedirs(output_dir, exist_ok=True)
    sft_output = os.path.join(output_dir, "synthetic_sft.jsonl")
    dpo_output = os.path.join(output_dir, "synthetic_dpo.jsonl")

    logger.info(f"Generating {num_samples} synthetic SFT samples...")
    sft_records = []
    dpo_records = []

    for i in range(1, num_samples + 1):
        rec = generate_synthetic_record_offline(i)
        sft_records.append(rec)
        dpo_records.append(generate_dpo_pair(rec))

    with open(sft_output, "w", encoding="utf-8") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(dpo_output, "w", encoding="utf-8") as f:
        for r in dpo_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(f"Synthetic generation complete:")
    logger.info(f" -> SFT: {sft_output} ({len(sft_records)} samples)")
    logger.info(f" -> DPO: {dpo_output} ({len(dpo_records)} preference pairs)")


def main():
    parser = argparse.ArgumentParser(description="Synthetic dataset generation")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data config")
    parser.add_argument("--samples", type=int, default=1200, help="Number of samples to generate")
    args = parser.parse_args()

    num_samples = args.samples
    output_dir = "data/synthetic"

    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            if "synthetic" in cfg and "num_samples" in cfg["synthetic"]:
                num_samples = cfg["synthetic"]["num_samples"]
            if "dataset" in cfg and "synthetic_dir" in cfg["dataset"]:
                output_dir = cfg["dataset"]["synthetic_dir"]

    run_synthetic_pipeline(num_samples, output_dir)


if __name__ == "__main__":
    main()
