"""Autonomous VPL Rule-to-AST Experiment: RE-NU-KO-TU"""
import math

VPL_SIGNATURE = [0.8391, 0.42, 0.42, 0.42, 0.42, 0.9025, 0.42, 0.42]
RULE_PIPELINE = ['RE-NU-KO-TU:DAMP', 'RE-NU-KO-TU:INV_SAFE', 'JUMP:UNSAFE_DIV', 'MUTATION_STABILIZER:DAMP']

def transform_element(x: float) -> float:
    return 1.0 / (1.0 / (abs(x / (1.0 + abs(x))) + 0.25)) / (1.0 + abs(1.0 / (1.0 / (abs(x / (1.0 + abs(x))) + 0.25))))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 're_nu_ko_tu', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
