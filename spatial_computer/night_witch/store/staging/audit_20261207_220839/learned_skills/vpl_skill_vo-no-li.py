"""Autonomous VPL Rule-to-AST Experiment: VO-NO-LI"""
import math

VPL_SIGNATURE = [0.4171, 0.4171, 0.4179, 0.4162, 0.4158, 0.4158, 0.4162, 0.4166]
RULE_PIPELINE = ['VO-NO-LI:OFFSET', 'VO-NO-LI:SQUARE', 'PATTERN_335:HARMONIC']

def transform_element(x: float) -> float:
    return math.sin((x + 0.12) * (x + 0.12) * 3.14159)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'vo_no_li', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
