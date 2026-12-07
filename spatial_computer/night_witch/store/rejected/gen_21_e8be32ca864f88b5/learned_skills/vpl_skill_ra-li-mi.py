"""Autonomous VPL Rule-to-AST Experiment: RA-LI-MI"""
import math

VPL_SIGNATURE = [0.4162, 0.4166, 0.4175, 0.4154, 0.415, 0.415, 0.4158, 0.4162]
RULE_PIPELINE = ['RA-LI-MI:OFFSET', 'RA-LI-MI:SQUARE', 'ENGLISH:DAMP', 'JUMP:SCALE', 'MUTATION_STABILIZER:DAMP']

def transform_element(x: float) -> float:
    return (x + 0.12) * (x + 0.12) / (1.0 + abs((x + 0.12) * (x + 0.12))) * 0.85 / (1.0 + abs((x + 0.12) * (x + 0.12) / (1.0 + abs((x + 0.12) * (x + 0.12))) * 0.85))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'ra_li_mi', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
