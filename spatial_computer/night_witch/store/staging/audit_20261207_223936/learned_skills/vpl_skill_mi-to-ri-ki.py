"""Autonomous VPL Rule-to-AST Experiment: MI-TO-RI-KI"""
import math

VPL_SIGNATURE = [0.42, 0.6322, 0.42, 0.42, 0.42, 1.0783, 0.42, 0.42]
RULE_PIPELINE = ['MI-TO-RI-KI:UNSAFE_DIV', 'MI-TO-RI-KI:SCALE', 'JUMP:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(1.0 / x * 0.85) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'mi_to_ri_ki', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
