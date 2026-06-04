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
        "description": "The current year of the policy since inception."
    },
    {
        "key": "age_of_life_insured",
        "label": "Age of Life Insured",
        "type": "integer",
        "default": 0,
        "description": "The current age of the life insured."
    },
    {
        "key": "outstanding_premiums",
        "label": "Outstanding Premiums",
        "type": "number",
        "default": 0,
        "description": "Total unpaid premiums that are due."
    },
    {
        "key": "future_installment_premiums",
        "label": "Future Installment Premiums",
        "type": "number",
        "default": 0,
        "description": "Future premiums required to complete the policy year's premiums."
    },
    {
        "key": "participating_fund_performance",
        "label": "Participating Fund Performance",
        "type": "select",
        "default": "4.25",
        "options": [
            {"value": "4.25", "label": "4.25% Illustrated Rate"},
            {"value": "3.00", "label": "3.00% Illustrated Rate"}
        ],
        "description": "The performance rate of the participating fund affecting bonus rates."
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
    {
        "key": "total_payout",
        "label": "Total Paid Amount",
        "type": "number",
        "description": "Final net payout after all calculations and deductions."
    }
]

def simulate(inputs):
    event = inputs.get("event", "death")
    if event == "death":
        sum_insured = inputs.get("sum_insured", 0)
        policy_year = inputs.get("policy_year", 1)
        age_of_life_insured = inputs.get("age_of_life_insured", 0)
        outstanding_premiums = inputs.get("outstanding_premiums", 0)
        future_installment_premiums = inputs.get("future_installment_premiums", 0)
        participating_fund_performance = inputs.get("participating_fund_performance", "4.25")

        reversionary_bonus_rate_table = {
            "4.25": 5,
            "3.00": 2.8
        }
        compounding_rate_table = {
            "4.25": 0.005,
            "3.00": 0.0028
        }

        reversionary_bonus_rate = reversionary_bonus_rate_table.get(participating_fund_performance, 0)
        compounding_rate = compounding_rate_table.get(participating_fund_performance, 0)

        reversionary_bonus = sum_insured * reversionary_bonus_rate / 1000

        if policy_year < 3:
            compounded_reversionary_bonus = 0
        else:
            compounded_reversionary_bonus = reversionary_bonus * (1 + compounding_rate) ** (policy_year - 3)

        if age_of_life_insured < 88:
            guaranteed_death_benefit = sum_insured * 1
        else:
            guaranteed_death_benefit = sum_insured

        total_benefit_before_deductions = max(sum_insured + compounded_reversionary_bonus, guaranteed_death_benefit)

        final_death_benefit = total_benefit_before_deductions - outstanding_premiums - future_installment_premiums

        return {
            "total_payout": final_death_benefit
        }
    else:
        return {
            "total_payout": 0
        }

if __name__ == "__main__":
    import json, sys
    print(json.dumps(simulate(json.loads(sys.stdin.read()))))