"""Autonomous VPL Rule-to-AST Experiment: VOCAL_MASTERY"""
import math

VPL_SIGNATURE = [0.4171, 0.4171, 0.4179, 0.4162, 0.4158, 0.4158, 0.4162, 0.4166]
RULE_PIPELINE = ['VOCAL_MASTERY:DAMP', 'VOCAL_MASTERY:INV_SAFE', 'NP.ARRAY([FLOAT(NP.CLIP(VOCAL_MASTERY, 0.0, 1.0))]),:HARMONIC', 'FLOAT(NP.CLIP(DATA["VOCAL_MASTERY"][0], 0.0, 1.0)):SCALE', 'AVOID_ASSERTIONERROR:SQUARE', 'MUTATION_STABILIZER:DAMP']

def transform_element(x: float) -> float:
    return math.sin(1.0 / (abs(x / (1.0 + abs(x))) + 0.25) * 3.14159) * 0.85 * (math.sin(1.0 / (abs(x / (1.0 + abs(x))) + 0.25) * 3.14159) * 0.85) / (1.0 + abs(math.sin(1.0 / (abs(x / (1.0 + abs(x))) + 0.25) * 3.14159) * 0.85 * (math.sin(1.0 / (abs(x / (1.0 + abs(x))) + 0.25) * 3.14159) * 0.85)))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'vocal_mastery', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
