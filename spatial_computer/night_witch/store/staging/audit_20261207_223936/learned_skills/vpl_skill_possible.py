"""Autonomous VPL Rule-to-AST Experiment: POSSIBLE"""
import math

VPL_SIGNATURE = [0.0342, 0.0682, -0.0286, 0.0142, 0.022, -0.0132, 0.0729, 0.0138]
RULE_PIPELINE = ['POSSIBLE:OFFSET']

def transform_element(x: float) -> float:
    return x + 0.12

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'possible', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
