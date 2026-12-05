"""Autonomous VPL Rule-to-AST Experiment: WITH_OPEN_SELF_RULES_JSON_PATH___R___ENCODING"""
import math

VPL_SIGNATURE = [0.42, 0.42, 0.9175, 0.42, 0.42, 0.7759, 0.42, 0.42]
RULE_PIPELINE = ['WITH_OPEN_SELF_RULES_JSON_PATH___R___ENCODING:SCALE', 'WITH_OPEN_SELF_RULES_JSON_PATH___R___ENCODING:OFFSET', 'NP.ARRAY([RULES_JSON], DTYPE=STR),:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(x * 0.85 + 0.12) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'with_open_self_rules_json_path___r___encoding', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
