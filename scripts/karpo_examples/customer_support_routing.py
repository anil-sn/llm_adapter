#!/usr/bin/env python3
"""
Karpo Decision - Customer Support Routing Example

Demonstrates high-accuracy routing of customer support tickets using
structured decision-making.

Usage:
    python customer_support_routing.py --model karpo-decision-31B
"""

import argparse
import httpx
import json
from typing import Dict, List


SAMPLE_TICKETS = [
    {
        "id": "TICK-1001",
        "customer": "John Doe",
        "subject": "URGENT: Account hacked, money missing!",
        "message": """
        My account was hacked yesterday! I see transactions I didn't make
        for $2,500. Please help immediately! This is an emergency!
        """,
        "created": "2026-11-24T14:30:00Z",
        "customer_tier": "premium",
        "previous_tickets": 2
    },
    {
        "id": "TICK-1002",
        "customer": "Jane Smith",
        "subject": "Question about pricing",
        "message": """
        Hi, I'm considering upgrading to the Pro plan. Can you tell me
        what the difference is between Pro and Enterprise? Thanks!
        """,
        "created": "2026-11-24T14:32:00Z",
        "customer_tier": "free",
        "previous_tickets": 0
    },
    {
        "id": "TICK-1003",
        "customer": "Bob Johnson",
        "subject": "Shipping delay",
        "message": """
        I ordered a product 2 weeks ago (Order #9876) and it still hasn't
        arrived. The tracking shows it's stuck in transit. When will it arrive?
        """,
        "created": "2026-11-24T14:35:00Z",
        "customer_tier": "standard",
        "previous_tickets": 5
    },
    {
        "id": "TICK-1004",
        "customer": "Alice Williams",
        "subject": "Feature request",
        "message": """
        Would love to see dark mode added to the mobile app. It's really
        bright at night and hurts my eyes. Thanks for considering!
        """,
        "created": "2026-11-24T14:40:00Z",
        "customer_tier": "premium",
        "previous_tickets": 1
    },
]


def build_routing_decision(ticket: Dict) -> Dict:
    """Build Karpo decision request for ticket routing."""

    state = f"""
    Support Ticket: {ticket['id']}
    Customer: {ticket['customer']} (Tier: {ticket['customer_tier']})
    Subject: {ticket['subject']}
    Message: {ticket['message'].strip()}

    Context:
    - Previous tickets: {ticket['previous_tickets']}
    - Submitted: {ticket['created']}
    """

    questions = {
        "urgency": {
            "type": "choice",
            "instructions": "What is the urgency level of this ticket?",
            "criteria": {
                "critical": "Immediate action required (security, payment, data loss)",
                "high": "Important but not emergency (service disruption, billing)",
                "medium": "Standard support request (questions, minor issues)",
                "low": "Non-urgent (feature requests, general inquiries)"
            }
        },
        "category": {
            "type": "choice",
            "instructions": "What category does this ticket belong to?",
            "criteria": {
                "security": "Security, fraud, account access",
                "billing": "Payments, refunds, subscriptions",
                "shipping": "Delivery, tracking, returns",
                "technical": "Product issues, bugs, errors",
                "sales": "Pricing, features, upgrades",
                "feedback": "Feature requests, suggestions"
            }
        },
        "route_to": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "security_team": "Security/fraud specialists",
                "billing_team": "Billing and payments team",
                "logistics_team": "Shipping and fulfillment team",
                "support_l1": "Level 1 support (general)",
                "support_l2": "Level 2 support (technical)",
                "sales_team": "Sales and account management",
                "product_team": "Product and engineering"
            }
        },
        "requires_manager": {
            "type": "noul",
            "instructions": "Should this ticket be escalated to a manager immediately?"
        },
        "auto_response_ok": {
            "type": "noul",
            "instructions": "Can this be handled with an automated response?"
        },
        "sla_hours": {
            "type": "number",
            "instructions": "What is the SLA response time in hours?"
        }
    }

    return {
        "state": state,
        "questions": questions
    }


def print_routing_decision(ticket: Dict, decision: Dict):
    """Pretty print the routing decision."""

    print(f"\n{'='*70}")
    print(f"Ticket: {ticket['id']} - {ticket['subject']}")
    print(f"{'='*70}")

    answers = decision["answers"]

    # Color coding
    urgency_colors = {
        "critical": "🔴",
        "high": "🟠",
        "medium": "🟡",
        "low": "🟢"
    }

    urgency_icon = urgency_colors.get(answers.get("urgency", "medium"), "⚪")

    print(f"{urgency_icon} Urgency: {answers.get('urgency', 'unknown').upper()}")
    print(f"📁 Category: {answers.get('category', 'unknown')}")
    print(f"👥 Route to: {answers.get('route_to', 'unknown')}")
    print(f"⏱️  SLA: {answers.get('sla_hours', 'N/A')} hours")

    if answers.get("requires_manager") == "yes":
        print(f"⚠️  Manager escalation required")

    if answers.get("auto_response_ok") == "yes":
        print(f"🤖 Can auto-respond")

    print(f"{'='*70}\n")


async def route_tickets(url: str, tickets: List[Dict]):
    """Route all tickets through Karpo."""

    print(f"\n🎯 Routing {len(tickets)} support tickets via Karpo Decision\n")

    async with httpx.AsyncClient() as client:
        for ticket in tickets:
            # Build decision request
            request = build_routing_decision(ticket)

            # Get decision
            response = await client.post(url, json=request, timeout=30.0)

            if response.status_code != 200:
                print(f"❌ Error routing {ticket['id']}: {response.status_code}")
                continue

            decision = response.json()

            # Print result
            print_routing_decision(ticket, decision)


def main():
    parser = argparse.ArgumentParser(description="Customer support routing example")
    parser.add_argument("--url", default="http://localhost:18440/v1/systemone",
                       help="Karpo server URL")
    parser.add_argument("--tickets-file", help="JSON file with tickets")

    args = parser.parse_args()

    # Load tickets
    if args.tickets_file:
        with open(args.tickets_file) as f:
            tickets = json.load(f)
    else:
        tickets = SAMPLE_TICKETS

    # Route tickets
    import asyncio
    asyncio.run(route_tickets(args.url, tickets))


if __name__ == "__main__":
    main()
