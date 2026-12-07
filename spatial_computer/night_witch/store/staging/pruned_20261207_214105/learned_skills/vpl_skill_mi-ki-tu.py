"""Autonomous VPL Rule-to-AST Experiment: MI-KI-TU"""
import math

VPL_SIGNATURE = [0.42, 0.42, 0.4315, 0.42, 0.42, 1.1153, 0.42, 0.42]
RULE_PIPELINE = ['MI-KI-TU:DAMP', 'MI-KI-TU:INV_SAFE', 'PATTERN_87:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(1.0 / (abs(x / (1.0 + abs(x))) + 0.25)) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'mi_ki_tu', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
