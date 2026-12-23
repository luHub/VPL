"""Autonomous VPL Rule-to-AST Experiment: ARM"""
import math

VPL_SIGNATURE = [0.5821, 0.582, 0.5819, 0.582, 0.5822, 0.582, 0.5822, 0.5819]
RULE_PIPELINE = ['ARM:SCALE']

def transform_element(x: float) -> float:
    return x * 0.85

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'arm', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
