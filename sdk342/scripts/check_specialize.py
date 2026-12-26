"""用真实 NRP 消息测试 128t 到 1t 的两种结构，错误输入不得修改原图。"""
import numpy as np
from mtk_converter.python.proto.nrpmodel_pb2 import SubgraphProto
from mtk_llm_sdk.q35 import specialize


def projection(reshape):
    g = SubgraphProto()
    for name, shape in [('x', [1, 128, 8]), ('out', [1, 128, 16])]:
        for n in shape:
            g.tensor_map[name].shape.dims.add().dim_value = n
    # 即使无关常量的字节碰巧匹配，定形也只能改 Reshape 引用的那一个。
    for name in ['other'] + (['shape'] if reshape else []):
        t = g.tensor_map[name]
        t.type = 3
        t.data.content = np.array([1, 128, -1], dtype=np.int32).tobytes()
    fc = g.operators.add()
    fc.type = 'FullyConnected'
    fc.attr_map['keep_dims'].bool_val = not reshape
    fc.attr_map['input_axis'].int_val = -1
    if reshape:
        op = g.operators.add()
        op.type = 'Reshape'
        op.inputs.extend(['flat', 'shape'])
        for d in [128, 16]:
            g.tensor_map['flat'].shape.dims.add().dim_value = d
    return g


for legacy in (True, False):
    g = projection(legacy)
    other = g.tensor_map['other'].data.content
    specialize(g, 128, 1)
    assert g.tensor_map['other'].data.content == other
    assert all(t.shape.dims[-2].dim_value == 1 for t in g.tensor_map.values() if not t.data.content)
    if legacy:
        assert list(np.frombuffer(g.tensor_map['shape'].data.content, np.int32)) == [1, 1, -1]

for defect in ('keep_dims', 'axis', 'time', 'batch', 'constant', 'missing_fc'):
    g = projection(defect == 'constant')
    if defect == 'keep_dims':
        g.operators[0].attr_map['keep_dims'].bool_val = False
    elif defect == 'axis':
        g.operators[0].attr_map['input_axis'].int_val = 1
    elif defect == 'time':
        g.tensor_map['x'].shape.dims[1].dim_value = 97
    elif defect == 'batch':
        g.tensor_map['out'].shape.dims[0].dim_value = 2
    elif defect == 'constant':
        g.tensor_map['shape'].data.content = np.array([1, 32, -1], np.int32).tobytes()
    else:
        del g.operators[:]
    before = g.SerializeToString(deterministic=True)
    try:
        specialize(g, 128, 1)
    except ValueError:
        assert g.SerializeToString(deterministic=True) == before
    else:
        raise AssertionError(defect)
print('[PASS] 两种投影定形与六种异常输入')
