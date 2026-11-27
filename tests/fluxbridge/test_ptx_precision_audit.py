"""Reject numeric precision changes while recognizing proven bit inspection."""
import importlib.util
from pathlib import Path
import pytest
path=Path(__file__).resolve().parents[2]/'scripts/bench/fluxbridge_ptx_audit.py'
spec=importlib.util.spec_from_file_location('ptx_type_check',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
inspect=module.inspect_float_instructions
CLASSIFIER='''
.visible .entry test() {
 { .reg .b32 %temp;
 mov.b64 {%temp, %r41}, %fd8;
 }
 mov.b32 %f2, %r41;
 abs.f32 %f1, %f2;
 setp.lt.f32 %p7, %f1, 0f4086232B;
 @%p7 bra label;
 setp.lt.f64 %p8, %fd8, 0d0000000000000000;
 setp.geu.f32 %p9, %f1, 0f40874800;
}
'''


def test_high_word_classification_retains_all_raw_instructions_and_proof():
    result=inspect(CLASSIFIER,'float64')
    assert len(result['raw_opposite_precision_instructions'])==3
    assert result['unexpected_float_instructions']==[]
    assert len(result['bit_classification_instructions'])==3
    assert result['bit_classification_proofs'][0]['double_register']=='%fd8'


@pytest.mark.parametrize('source',[
    CLASSIFIER.replace('mov.b64 {%temp, %r41}, %fd8;','cvt.rn.f32.f64 %f2, %fd8;'),
    CLASSIFIER.replace('mov.b32 %f2, %r41;','ld.param.f32 %f2, [physical_value];'),
    CLASSIFIER.replace('mov.b64 {%temp, %r41}, %fd8;','mov.b64 {%r41, %temp}, %fd8;'),
    CLASSIFIER.replace('abs.f32 %f1, %f2;','add.f32 %f1, %f2, 0f3F800000;'),
    CLASSIFIER.replace('}\n',' add.f32 %f3, %f1, %f2;\n}\n'),
])
def test_actual_conversion_arithmetic_and_low_word_are_not_exempted(source):
    assert inspect(source,'float64')['unexpected_float_instructions']


def test_register_reuse_in_another_entry_does_not_inherit_the_classification():
    other=CLASSIFIER.replace('test()','other()').replace('mov.b64 {%temp, %r41}, %fd8;','ld.param.u32 %r41, [physical_value];')
    result=inspect(CLASSIFIER+other,'float64')
    assert len(result['bit_classification_proofs'])==1
    assert len(result['unexpected_float_instructions'])==3


def test_fp32_never_exempts_double_instructions():
    assert inspect(CLASSIFIER,'float32')['unexpected_float_instructions']


def test_unreachable_backward_is_separate_but_reachable_derivative_helper_is_primal():
    source='''
.visible .entry operator_cuda_kernel_forward() {
 call.uni helper, ();
}
.func helper() {
 add.f64 %fd1, %fd2, %fd3;
}
.visible .entry operator_cuda_kernel_backward() {
 cvt.rn.f32.f64 %f1, %fd2;
}
.func adj_kernel_hessian() {
 cvt.rn.f32.f64 %f1, %fd2;
}
'''
    result=inspect(source,'float64')
    assert result['unexpected_float_instructions']==[]
    assert len(result['unreachable_nonprimal_instructions'])==2
    # A derivative helper called as a primal may never escape the type audit.
    called=source.replace('call.uni helper, ();','call.uni adj_kernel_hessian, ();')
    assert len(inspect(called,'float64')['unexpected_float_instructions'])==1


def test_indirect_calls_fail_conservatively():
    source='''
.visible .entry operator_cuda_kernel_forward() {
 call.uni %rd1, ();
}
.func unknown() {
 cvt.rn.f32.f64 %f1, %fd2;
}
'''
    assert inspect(source,'float64')['unexpected_float_instructions']
