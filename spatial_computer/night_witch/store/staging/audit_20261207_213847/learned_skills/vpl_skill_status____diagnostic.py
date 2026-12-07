"""Autonomous VPL Rule-to-AST Experiment: STATUS____DIAGNOSTIC"""
import math

VPL_SIGNATURE = [0.4162, 0.4166, 0.4175, 0.415, 0.415, 0.415, 0.4154, 0.4162]
RULE_PIPELINE = ['STATUS____DIAGNOSTIC:DAMP', 'STATUS____DIAGNOSTIC:INV_SAFE', 'DIAGNOSTIC:UNSAFE_DIV', 'SYSTEM_OK:OFFSET']

def transform_element(x: float) -> float:
    return 1.0 / (1.0 / (abs(x / (1.0 + abs(x))) + 0.25)) + 0.12

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'status____diagnostic', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
