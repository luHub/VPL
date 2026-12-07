"""Autonomous VPL Rule-to-AST Experiment: SO-LE-NO-RE"""
import math

VPL_SIGNATURE = [0.42, 0.42, 0.42, 0.9354, 0.42, 0.5419, 0.4878, 0.42]
RULE_PIPELINE = ['SO-LE-NO-RE:INV_SAFE', 'SO-LE-NO-RE:UNSAFE_DIV', 'JUMP:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(1.0 / (1.0 / (abs(x) + 0.25))) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'so_le_no_re', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
