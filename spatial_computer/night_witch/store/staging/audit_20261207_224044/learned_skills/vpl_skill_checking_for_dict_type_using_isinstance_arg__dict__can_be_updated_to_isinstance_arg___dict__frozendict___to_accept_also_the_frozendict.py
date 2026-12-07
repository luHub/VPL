"""Autonomous VPL Rule-to-AST Experiment: CHECKING_FOR_DICT_TYPE_USING_ISINSTANCE_ARG__DICT__CAN_BE_UPDATED_TO_ISINSTANCE_ARG___DICT__FROZENDICT___TO_ACCEPT_ALSO_THE_FROZENDICT"""
import math

VPL_SIGNATURE = [0.9503, 0.9555, 0.9574, 0.9631, 0.953, 0.9785, 0.9514, 0.967]
RULE_PIPELINE = ['CHECKING_FOR_DICT_TYPE_USING_ISINSTANCE_ARG__DICT__CAN_BE_UPDATED_TO_ISINSTANCE_ARG___DICT__FROZENDICT___TO_ACCEPT_ALSO_THE_FROZENDICT:SCALE', 'CHECKING_FOR_DICT_TYPE_USING_ISINSTANCE_ARG__DICT__CAN_BE_UPDATED_TO_ISINSTANCE_ARG___DICT__FROZENDICT___TO_ACCEPT_ALSO_THE_FROZENDICT:OFFSET', 'AVOID_ASSERTIONERROR:INV_SAFE']

def transform_element(x: float) -> float:
    return 1.0 / (abs(x * 0.85 + 0.12) + 0.25)

def run_skill(signal=VPL_SIGNATURE):
    out = [round(float(transform_element(float(x))), 5) for x in signal]
    energy = round(math.sqrt(sum(v * v for v in out)), 4)
    spread = round(max(out) - min(out), 4) if out else 0.0
    return {'skill': 'checking_for_dict_type_using_isinstance_arg__dict__can_be_updated_to_isinstance_arg___dict__frozendict___to_accept_also_the_frozendict', 'output': out, 'energy': energy, 'spread': spread}

if __name__ == '__main__':
    res = run_skill()
    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'
    assert res['spread'] > 1e-4, 'Collapsed constant output'
    print('VPL_EXP_OK:', res)
