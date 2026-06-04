INPUT_SCHEMA = [
    {
        "key": "sum_insured",
        "label": "Sum Insured",
        "type": "number",
        "default": 0,
        "description": "The initial amount of coverage purchased."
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
        "default": "3.00",
        "options": [
            {"value": "3.00", "label": "3.00% Illustrated Rate"},
            {"value": "4.25", "label": "4.25% Illustrated Rate"}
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
            {"value": "tpd", "label": "Total and Permanent Disability"}
        ]
    },
    {
        "key": "age_at_death",
        "label": "Age at Death",
        "type": "integer",
        "default": 0,
        "description": "The age of the insured at the time of death.",
        "event_scope": ["death"]
    },
    {
        "key": "ci_stage",
        "label": "Critical Illness Stage",
        "type": "select",
        "default": "early",
        "options": [
            {"value": "early", "label": "Early Stage"},
            {"value": "intermediate", "label": "Intermediate Stage"},
            {"value": "major", "label": "Major Stage"}
        ],
        "description": "The stage of critical illness diagnosed.",
        "event_scope": ["critical_illness"]
    }
]

OUTPUT_SCHEMA = [
    {"key": "total_payout", "label": "Total Paid Amount", "type": "number", "description": "Final net payout for death benefit."},
    {"key": "ci_payout", "label": "Critical Illness Payout", "type": "number", "description": "Final payout for critical illness."},
    {"key": "tpd_payout", "label": "TPD Payout", "type": "number", "description": "Final payout for total and permanent disability."}
]

def simulate(inputs):
    sum_insured = float(inputs.get("sum_insured", 0))
    policy_year = int(inputs.get("policy_year", 1))
    illustrated_return_rate = inputs.get("illustrated_return_rate", "3.00")
    event = inputs.get("event", "death")
    
    # Initialize outputs
    total_payout = 0
    ci_payout = 0
    tpd_payout = 0

    if event == "death":
        age_at_death = int(inputs.get("age_at_death", 0))
        
        # Calculate Guaranteed Death Benefit
        if age_at_death < 75:
            guaranteed_death_benefit = sum_insured * 1
        else:
            guaranteed_death_benefit = sum_insured
        
        # Calculate Reversionary Bonus
        reversionary_bonus = sum_insured * 3 / 1000 * (1 + 0.003) ** policy_year
        
        # Terminal Bonus Rate Lookup
        terminal_bonus_rate_table = {
            "3.00": {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0},
            "4.25": {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
        }
        terminal_bonus_rate = terminal_bonus_rate_table.get(illustrated_return_rate, {}).get(policy_year, 0.0)
        
        # Calculate Terminal Bonus
        terminal_bonus = reversionary_bonus * terminal_bonus_rate
        
        # Calculate Total Death Benefit
        total_death_benefit = max(sum_insured + reversionary_bonus + terminal_bonus, guaranteed_death_benefit)
        
        # Final Payout for Death
        total_payout = total_death_benefit

    elif event == "critical_illness":
        ci_stage = inputs.get("ci_stage", "early")
        
        # Calculate CI Benefit
        if ci_stage in ["early", "intermediate"]:
            ci_benefit = min(sum_insured, 350000)
        elif ci_stage == "major":
            ci_benefit = sum_insured
        
        # Final Payout for Critical Illness
        ci_payout = ci_benefit

    elif event == "tpd":
        # Advance Death Benefit for TPD
        # Assuming total_death_benefit is calculated as in the death scenario
        age_at_death = int(inputs.get("age_at_death", 0))
        
        if age_at_death < 75:
            guaranteed_death_benefit = sum_insured * 1
        else:
            guaranteed_death_benefit = sum_insured
        
        reversionary_bonus = sum_insured * 3 / 1000 * (1 + 0.003) ** policy_year
        terminal_bonus_rate = terminal_bonus_rate_table.get(illustrated_return_rate, {}).get(policy_year, 0.0)
        terminal_bonus = reversionary_bonus * terminal_bonus_rate
        total_death_benefit = max(sum_insured + reversionary_bonus + terminal_bonus, guaranteed_death_benefit)
        
        # Final Payout for TPD
        tpd_payout = total_death_benefit

    return {
        "total_payout": total_payout,
        "ci_payout": ci_payout,
        "tpd_payout": tpd_payout
    }

if __name__ == "__main__":
    import json, sys
    print(json.dumps(simulate(json.loads(sys.stdin.read()))))