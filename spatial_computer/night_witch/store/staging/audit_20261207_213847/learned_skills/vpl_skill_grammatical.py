"""Autonomous VPL Rule-to-AST Experiment: GRAMMATICAL"""
import math

VPL_SIGNATURE = [0.4171, 0.4175, 0.4179, 0.4162, 0.4158, 0.4162, 0.4166, 0.4171]
RULE_PIPELINE = ['GRAMMATICAL:SQUARE', 'GRAMMATICAL:HARMONIC', 'AND:DAMP', 'ENGLISH:DAMP', 'JUMP:SCALE']

def transform_element(x: float) -> float:
    return math.sin(x * x * 3.14159) / (1.0 + abs(math.sin(x * x * 3.14159))) / (1.0 + abs(math.sin(x * x * 3.14159) / (1.0 + abs(math.sin(x * x * 3.14159))))) * 0.85

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'grammatical', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
