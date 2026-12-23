"""Autonomous VPL Rule-to-AST Experiment: HARMONIC_PROBE"""
import math

VPL_SIGNATURE = [0.7817, 0.8189, 0.7794, 0.8563, 0.8527, 0.7736, 0.7748, 0.7785]
RULE_PIPELINE = ['HARMONIC_PROBE:SCALE']

def transform_element(x: float) -> float:
    return x * 0.85

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'harmonic_probe', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
