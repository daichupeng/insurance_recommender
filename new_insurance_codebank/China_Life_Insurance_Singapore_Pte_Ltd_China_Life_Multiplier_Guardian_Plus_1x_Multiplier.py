INPUT_SCHEMA = [
    {
        "key": "sum_insured",
        "label": "Sum Insured",
        "type": "number",
        "default": 0,
        "description": "The base amount of coverage provided by the policy."
    },
    {
        "key": "policy_year",
        "label": "Policy Year",
        "type": "integer",
        "default": 1,
        "description": "The current year of the policy in force."
    },
    {
        "key": "illustrated_return_rate",
        "label": "Illustrated Return Rate",
        "type": "select",
        "default": "4.25",
        "options": [
            {"value": "4.25", "label": "4.25% Illustrated Rate"},
            {"value": "3.00", "label": "3.00% Illustrated Rate"}
        ],
        "description": "The assumed rate of return for calculating bonuses."
    },
    {
        "key": "event",
        "label": "Event",
        "type": "select",
        "default": "death",
        "options": [
            {"value": "death", "label": "Death"},
            {"value": "critical_illness", "label": "Critical Illness"},
            {"value": "tpd", "label": "Total Permanent Disability"}
        ]
    }
]

OUTPUT_SCHEMA = [
    {"key": "total_payout", "label": "Total Paid Amount", "type": "number", "description": "Final net payout for the selected event."},
    {"key": "death_benefit", "label": "Death Benefit", "type": "number", "description": "Calculated death benefit."},
    {"key": "ci_benefit", "label": "Critical Illness Benefit", "type": "number", "description": "Calculated critical illness benefit."},
    {"key": "tpd_benefit", "label": "TPD Benefit", "type": "number", "description": "Calculated total permanent disability benefit."}
]

def simulate(inputs):
    sum_insured = float(inputs.get("sum_insured", 0))
    policy_year = int(inputs.get("policy_year", 1))
    illustrated_return_rate = inputs.get("illustrated_return_rate", "4.25")
    event = inputs.get("event", "death")

    terminal_bonus_rates = {
        1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.45,
        6: 0.45, 7: 0.45, 8: 0.45, 9: 0.45, 10: 0.9,
        11: 0.9, 12: 0.9, 13: 0.9, 14: 0.9
    }

    death_benefit = 0
    ci_benefit = 0
    tpd_benefit = 0

    if event == "death":
        reversionary_bonus = sum_insured * (5 if illustrated_return_rate == "4.25" else 2.8) / 1000
        accumulated_reversionary_bonus = reversionary_bonus * policy_year
        terminal_bonus = accumulated_reversionary_bonus * terminal_bonus_rates.get(policy_year, 0)
        death_benefit = max(sum_insured + accumulated_reversionary_bonus + terminal_bonus, sum_insured)
        total_payout = death_benefit

    elif event == "critical_illness":
        # Assuming the critical illness is "Angioplasty & Other Invasive Treatment for Coronary Artery"
        angioplasty_payout = min(0.10 * sum_insured, 25000)
        ci_benefit = angioplasty_payout
        total_payout = ci_benefit

    elif event == "tpd":
        tpd_benefit = sum_insured
        total_payout = tpd_benefit

    return {
        "total_payout": total_payout,
        "death_benefit": death_benefit,
        "ci_benefit": ci_benefit,
        "tpd_benefit": tpd_benefit
    }

if __name__ == "__main__":
    import json, sys
    print(json.dumps(simulate(json.loads(sys.stdin.read()))))