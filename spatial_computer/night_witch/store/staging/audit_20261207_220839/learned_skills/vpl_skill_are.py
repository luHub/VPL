"""Autonomous VPL Rule-to-AST Experiment: ARE"""
import math

VPL_SIGNATURE = [0.4171, 0.4171, 0.4179, 0.4162, 0.4158, 0.4158, 0.4162, 0.4166]
RULE_PIPELINE = ['ARE:SCALE', 'ARE:OFFSET', 'REALITY:SQUARE', 'JUMP:DAMP', 'MUTATION_STABILIZER:DAMP']

def transform_element(x: float) -> float:
    return (x * 0.85 + 0.12) * (x * 0.85 + 0.12) / (1.0 + abs((x * 0.85 + 0.12) * (x * 0.85 + 0.12))) / (1.0 + abs((x * 0.85 + 0.12) * (x * 0.85 + 0.12) / (1.0 + abs((x * 0.85 + 0.12) * (x * 0.85 + 0.12)))))

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'are', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
