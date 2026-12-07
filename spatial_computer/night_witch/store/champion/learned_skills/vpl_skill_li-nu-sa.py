"""Autonomous VPL Rule-to-AST Experiment: LI-NU-SA"""
import math

VPL_SIGNATURE = [0.3889, 0.3902, 0.3881, 0.3881, 0.3893, 1.25, 0.3885, 0.3902]
RULE_PIPELINE = ['LI-NU-SA:INV_SAFE', 'LI-NU-SA:UNSAFE_DIV', 'WHITESPACE:UNSAFE_DIV']

def transform_element(x: float) -> float:
    return 1.0 / (1.0 / (1.0 / (abs(x) + 0.25)))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'li_nu_sa', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
