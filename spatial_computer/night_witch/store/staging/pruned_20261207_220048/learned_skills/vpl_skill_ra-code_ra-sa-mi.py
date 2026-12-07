"""Autonomous VPL Rule-to-AST Experiment: RA-CODE_RA-SA-MI"""
import math

VPL_SIGNATURE = [0.8727, 0.7978, 0.8951, 0.8085, 0.9102, 0.8177, 0.7429, 0.8083]
RULE_PIPELINE = ['RA-CODE_RA-SA-MI:OFFSET', 'RA-CODE_RA-SA-MI:SQUARE', 'PATTERN_174:HARMONIC']

def transform_element(x: float) -> float:
    return math.sin((x + 0.12) * (x + 0.12) * 3.14159)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'ra_code_ra_sa_mi', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
