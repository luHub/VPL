"""Autonomous VPL Rule-to-AST Experiment: KA-VI-RU"""
import math

VPL_SIGNATURE = [0.42, 0.42, 0.42, 0.42, 1.2305, 0.42, 0.42, 0.42]
RULE_PIPELINE = ['KA-VI-RU:DAMP', 'KA-VI-RU:INV_SAFE', 'REALITY:DAMP', 'JUMP:SCALE', 'MUTATION_STABILIZER:DAMP']

def transform_element(x: float) -> float:
    return 1.0 / (abs(x / (1.0 + abs(x))) + 0.25) / (1.0 + abs(1.0 / (abs(x / (1.0 + abs(x))) + 0.25))) * 0.85 / (1.0 + abs(1.0 / (abs(x / (1.0 + abs(x))) + 0.25) / (1.0 + abs(1.0 / (abs(x / (1.0 + abs(x))) + 0.25))) * 0.85))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'ka_vi_ru', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
