INPUT_SCHEMA = [
    {
        "key": "sum_insured",
        "label": "Sum Insured",
        "type": "number",
        "default": 0,
        "description": "The guaranteed amount payable upon death."
    },
    {
        "key": "amounts_owing",
        "label": "Amounts Owing",
        "type": "number",
        "default": 0,
        "description": "Any outstanding debts or loans against the policy."
    },
    {
        "key": "outstanding_premium",
        "label": "Outstanding Premium",
        "type": "number",
        "default": 0,
        "description": "Premiums that are due but not yet paid."
    },
    {
        "key": "future_instalment_premiums",
        "label": "Future Instalment Premiums",
        "type": "number",
        "default": 0,
        "description": "Future premiums required to complete the full year's premiums."
    },
    {
        "key": "illustrated_return_rate",
        "label": "Illustrated Return Rate",
        "type": "select",
        "default": "3.00",
        "options": [
            {"value": "3.00", "label": "3.00% Illustrated Rate"},
            {"value": "4.25", "label": "4.25% Illustrated Rate"}
        ],
        "description": "The assumed investment return rate for calculating bonuses."
    },
    {
        "key": "policy_years_completed",
        "label": "Policy Years Completed",
        "type": "integer",
        "default": 0,
        "description": "Number of full policy years completed."
    },
    {
        "key": "event",
        "label": "Event",
        "type": "select",
        "default": "death",
        "options": [
            {"value": "death", "label": "Death"}
        ]
    }
]

OUTPUT_SCHEMA = [
    {"key": "total_payout", "label": "Total Paid Amount", "type": "number", "description": "Final net payout upon death."}
]

def simulate(inputs):
    event = inputs.get("event", "death")
    if event == "death":
        sum_insured = inputs.get("sum_insured", 0)
        amounts_owing = inputs.get("amounts_owing", 0)
        outstanding_premium = inputs.get("outstanding_premium", 0)
        future_instalment_premiums = inputs.get("future_instalment_premiums", 0)
        illustrated_return_rate = inputs.get("illustrated_return_rate", "3.00")
        policy_years_completed = inputs.get("policy_years_completed", 0)

        reversionary_bonus_rate_table = {
            "3.00": 2.8,
            "4.25": 5.0
        }
        compounding_rate_table = {
            "3.00": 0.0028,
            "4.25": 0.005
        }
        terminal_bonus_rate_table = {
            "1-4": {
                "3.00": 0.12,
                "4.25": 0.12
            },
            "5-9": {
                "3.00": 0.36,
                "4.25": 0.36
            }
        }

        if 1 <= policy_years_completed <= 4:
            terminal_bonus_rate = terminal_bonus_rate_table["1-4"][illustrated_return_rate]
        elif 5 <= policy_years_completed <= 9:
            terminal_bonus_rate = terminal_bonus_rate_table["5-9"][illustrated_return_rate]
        else:
            terminal_bonus_rate = 0

        reversionary_bonus_rate = reversionary_bonus_rate_table[illustrated_return_rate]
        compounding_rate = compounding_rate_table[illustrated_return_rate]

        reversionary_bonus = sum_insured * reversionary_bonus_rate / 1000
        compounded_reversionary_bonus = reversionary_bonus * (1 + compounding_rate)
        terminal_bonus = compounded_reversionary_bonus * terminal_bonus_rate
        total_deductions = amounts_owing + outstanding_premium + future_instalment_premiums

        total_payout = sum_insured + compounded_reversionary_bonus + terminal_bonus - total_deductions

        return {
            "total_payout": total_payout
        }
    else:
        return {
            "total_payout": 0
        }

if __name__ == "__main__":
    import json, sys
    print(json.dumps(simulate(json.loads(sys.stdin.read()))))