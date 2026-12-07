"""Autonomous VPL Rule-to-AST Experiment: VERB"""
import math

VPL_SIGNATURE = [0.5666, 0.5779, 0.5958, 0.59, 0.5912, 0.5988, 0.5979, 0.8818]
RULE_PIPELINE = ['VERB:UNSAFE_DIV', 'VERB:SCALE', 'WORD:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(1.0 / x * 0.85) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'verb', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
