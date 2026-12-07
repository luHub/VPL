"""Autonomous VPL Rule-to-AST Experiment: TO-NU-KO"""
import math

VPL_SIGNATURE = [0.42, 0.42, 0.42, 1.021, 0.5103, 0.42, 0.4623, 0.42]
RULE_PIPELINE = ['TO-NU-KO:SQUARE', 'TO-NU-KO:HARMONIC', 'PATTERN_183:HARMONIC']

def transform_element(x: float) -> float:
    return math.sin(math.sin(x * x * 3.14159) * 3.14159)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'to_nu_ko', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
