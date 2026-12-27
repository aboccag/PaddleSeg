"""
Models whose code read a run-time size as a Python number export with a dynamic
batch size, height and width, and the exported graph gives the dygraph output.

    python -m pytest tests/unit
"""

import importlib
import os
import re
import sys

import cv2
import numpy as np
import paddle
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tools/model')]

from paddleseg.deploy.export import WrappedModel
from paddleseg.models import gscnn, layers, upernet_cae
from paddleseg.models.backbones import hrformer, resnet_vd, swin_transformer
from paddleseg.models.dmnet import DCM, DMNet
from paddleseg.models.ginet import GINet
from paddleseg.models.layers import ms_deformable_attention as msda
from paddleseg.models.maskformer import MaskFormer
from paddleseg.models.mscale_ocrnet import MscaleOCRNet
from paddleseg.models.rtformer import RTFormer
from paddleseg.models.segnet import SegNet


def run_exported(layer, path, inputs, shape):
    """Export `layer` for `shape`, load it in Paddle Inference, run it on every input."""
    layer.eval()
    net = paddle.jit.to_static(
        layer,
        input_spec=[paddle.static.InputSpec(
            shape=shape, dtype='float32')],
        full_graph=True)
    prefix = os.path.join(str(path), 'model')
    paddle.jit.save(net, prefix)
    graph = [prefix + s for s in ('.json', '.pdmodel')
             if os.path.exists(prefix + s)][0]
    config = paddle.inference.Config(graph, prefix + '.pdiparams')
    config.disable_gpu()
    config.disable_mkldnn()
    config.switch_ir_optim(False)
    config.delete_pass('inplace_pass')
    predictor = paddle.inference.create_predictor(config)
    outputs = []
    for x in inputs:
        predictor.get_input_handle(predictor.get_input_names()[0]).copy_from_cpu(
            x)
        predictor.run()
        outputs.append(
            predictor.get_output_handle(predictor.get_output_names()[0])
            .copy_to_cpu())
    return outputs


class First(paddle.nn.Layer):
    """The first output of a model that returns a list."""

    def __init__(self, model):
        super().__init__()
        # what tools/export.py exports
        whole = isinstance(model, (MaskFormer, RTFormer, gscnn.GSCNN, GINet))
        self.model = WrappedModel(model, 'softmax') if whole else model

    def forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, (list, tuple)) else out


def swin_micro():
    # window 7 on sides that are not its multiples: every padding is used
    return swin_transformer.SwinTransformer(
        embed_dim=24, depths=[2, 2, 2, 2], num_heads=[2, 2, 2, 2])


def build(name):
    if name == 'swin':
        return swin_micro()
    if name == 'maskformer':
        return MaskFormer(
            5, swin_transformer.SwinTransformer_tiny_patch4_window7_224_maskformer())
    if name == 'hrformer':
        return hrformer.HRFormer_small()
    if name == 'rtformer':
        return RTFormer(
            5,
            layer_nums=[1, 1, 1, 1, 1],
            base_channels=16,
            cross_size=4,
            num_heads=2)
    if name == 'dcm':
        return paddle.nn.Sequential(DCM(3, True, 3, 8), DCM(2, True, 8, 8))
    if name == 'gscnn':
        return gscnn.GSCNN(5, resnet_vd.ResNet50_vd(output_stride=8))
    if name == 'segnet':
        return SegNet(5)
    if name == 'ginet':
        net = GINet(5, resnet_vd.ResNet50_vd(output_stride=8))
        # as built, the embedding is zero and its batch norms are the identity
        net.head.inp.set_value(paddle.randn(net.head.inp.shape))
        for bn in (net.head.fc1[1], net.head.fc2[1]):
            for tensor in (bn._mean, bn._variance, bn.weight, bn.bias):
                tensor.set_value(paddle.rand(tensor.shape) + .5)
        return net


@pytest.mark.parametrize('name', [
    'swin', 'maskformer', 'hrformer', 'rtformer', 'dcm', 'gscnn', 'ginet',
    'segnet'
])
def test_exported_graph_gives_the_dygraph_output(name, tmp_path):
    paddle.seed(0)
    rng = np.random.RandomState(0)
    net = First(build(name))
    net.eval()
    sizes = [(1, 64, 96), (2, 96, 64), (1, 128, 160)]
    if name in ('swin', 'maskformer'):
        sizes.append((1, 101, 75))
    inputs = [rng.rand(b, 3, h, w).astype('float32') for b, h, w in sizes]
    with paddle.no_grad():
        expected = [net(paddle.to_tensor(x)).numpy() for x in inputs]
    # a model that has not run yet, as in tools/export.py
    fresh = First(build(name))
    fresh.set_state_dict(net.state_dict())
    outputs = run_exported(fresh, tmp_path, inputs, [None, 3, None, None])
    for out, exp in zip(outputs, expected):
        assert out.shape == exp.shape
        np.testing.assert_allclose(
            out, exp, rtol=0, atol=2e-5 * max(1., np.abs(exp).max()))


class ClassEmbedding(paddle.nn.Layer):
    """What GINet's head makes of its class vectors: an untrained network hardly
    lets it through to the logits."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        out = self.head._embed(self.head.fc1, self.head.inp)
        return self.head._embed(self.head.fc2, out) + 0 * x.mean()


def test_exported_ginet_normalises_the_class_embedding(tmp_path):
    paddle.seed(0)
    head = build('ginet').head
    head.eval()
    with paddle.no_grad():
        exp = head.fc2(head.fc1(head.inp)).numpy()
    assert exp.std() > 0.1
    x = np.ones((1, 3, 8, 8), 'float32')
    out, = run_exported(ClassEmbedding(head), tmp_path, [x],
                        [None, 3, None, None])
    np.testing.assert_allclose(
        out, exp, rtol=0, atol=2e-5 * max(1., np.abs(exp).max()))


def test_dmnet_to_static_follows_dygraph_when_the_shape_changes():
    """`--to_static_training`: training, then an evaluation of batch 1."""

    def net():
        return DMNet(
            5, resnet_vd.ResNet18_vd(), mid_channels=8, filter_sizes=[1, 3])

    paddle.seed(0)
    dygraph, static = net(), net()
    static.set_state_dict(dygraph.state_dict())
    traced = paddle.jit.to_static(static)
    rng = np.random.RandomState(0)
    for training, shape in [(True, (2, 3, 64, 64)), (False, (1, 3, 96, 128)),
                            (True, (2, 3, 64, 96)), (False, (1, 3, 128, 128)),
                            (True, (3, 3, 96, 64))]:
        x = rng.randn(*shape).astype('float32')
        results = []
        for model, call in ((dygraph, dygraph), (static, traced)):
            model.train() if training else model.eval()
            model.clear_gradients()
            outputs = call(paddle.to_tensor(x))
            if training:
                sum((o**2).mean() for o in outputs).backward()
            results.append([o.numpy() for o in outputs] + [
                p.grad.numpy() for p in model.parameters()
                if training and p.grad is not None
            ])
        assert len(results[0]) == len(results[1]) > (2 if training else 0)
        for exp, out in zip(*results):
            np.testing.assert_allclose(
                out, exp, rtol=0, atol=1e-4 * max(1e-3, np.abs(exp).max()))


class CannyInput(paddle.nn.Layer):
    """The edges that GSCNN's head receives."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.head.cw.register_forward_pre_hook(self.keep)

    def keep(self, layer, inputs):
        self.edges = inputs[0][:, 1:]

    def forward(self, x):
        self.model(x)
        return self.edges


def test_exported_gscnn_wraps_the_image_as_dygraph_does(tmp_path):
    rng = np.random.RandomState(0)
    image = cv2.GaussianBlur(
        rng.randint(0, 256, (96, 128, 3)).astype('uint8'), (0, 0), 2)
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX) / 255.
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    x = ((image - mean) / std).astype('float32').transpose(2, 0, 1)[None]
    assert x.min() < -1 and x.max() > 1
    extreme = x.copy()
    extreme[0, :, 40:44, 40:44] = np.float32([np.nan, np.inf, -np.inf, 1e30])
    extreme[0, :, 60:64, 60:64] = np.float32([-3e3, 3e3, -8.7, 8.7])

    paddle.seed(0)
    net = build('gscnn')
    net.eval()
    with paddle.no_grad():
        edges = [CannyInput(net)(paddle.to_tensor(v)).numpy()
                 for v in (x, extreme)]
        logit = net(paddle.to_tensor(x))[0].numpy()
    assert edges[0].any() and not edges[0].all()

    def fresh():
        copy = build('gscnn')
        copy.set_state_dict(net.state_dict())
        return copy

    spec = [None, 3, None, None]
    for out, exp in zip(
            run_exported(CannyInput(fresh()), tmp_path, [x, extreme], spec),
            edges):
        np.testing.assert_array_equal(out, exp)
    out, = run_exported(First(fresh()), tmp_path, [x], spec)
    exp = paddle.nn.functional.softmax(paddle.to_tensor(logit), axis=1).numpy()
    np.testing.assert_allclose(out, exp, rtol=0, atol=2e-5)


class ThreeScales(MscaleOCRNet):
    """The fusion of MscaleOCRNet, its network replaced by the image itself."""

    def __init__(self, scales):
        paddle.nn.Layer.__init__(self)
        self.scales, self.sizes = scales, []

    def _fwd(self, x):
        self.sizes.append(tuple(x.shape[2:]))
        return {
            'pred_out': x[:, :2],
            'aux_out': x[:, :2],
            'logit_attn': paddle.nn.functional.sigmoid(x[:, 2:])
        }

    def forward(self, x):
        return self.nscale_forward(x, self.scales)[0]


@pytest.mark.parametrize('scales, sizes', [
    ([.5, 1., 2.], [(140, 200), (70, 100), (35, 50)]),
    # the scales are rounded to float32 before the size is truncated
    ([.7, 1., 1.3], [(90, 129), (70, 100), (48, 69)]),
])
def test_mscale_ocrnet_fusion(scales, sizes, tmp_path):
    x = np.random.RandomState(0).randn(1, 3, 70, 100).astype('float32')
    net = ThreeScales(scales)
    net.eval()
    exp = net(paddle.to_tensor(x)).numpy()
    assert net.sizes == sizes
    fresh = ThreeScales(scales)
    out, = run_exported(fresh, tmp_path, [x], [None, 3, None, None])
    np.testing.assert_allclose(out, exp, rtol=0, atol=1e-5)


class PatchEmbed(paddle.nn.Layer):
    """What UPerNetCAE reads of its backbone: four sequences and a shape."""

    def __init__(self):
        super().__init__()
        self.proj = paddle.nn.Conv2D(3, 768, 16, 16)

    def forward(self, x):
        x = self.proj(x)
        return [x.flatten(2).transpose([0, 2, 1])] * 4, x.shape


def test_upernet_cae_exports_with_a_dynamic_batch(tmp_path, monkeypatch):
    # no CPU kernel for the synchronised one; tools/export.py converts it
    monkeypatch.setattr(upernet_cae.nn, 'SyncBatchNorm', paddle.nn.BatchNorm2D)

    def net():
        return First(
            upernet_cae.UPerNetCAE(
                5, PatchEmbed(), [0, 1, 2, 3], channels=16, fpn_channels=16,
                head_channels=768, channels_fpn=[768] * 4))

    paddle.seed(0)
    model, fresh = net(), net()
    fresh.set_state_dict(model.state_dict())
    model.eval()
    inputs = [
        np.random.RandomState(0).rand(b, 3, 64, 96).astype('float32')
        for b in (1, 2)
    ]
    with paddle.no_grad():
        expected = [model(paddle.to_tensor(x)).numpy() for x in inputs]
    outputs = run_exported(fresh, tmp_path, inputs, [None, 3, 64, 96])
    for out, exp in zip(outputs, expected):
        np.testing.assert_allclose(
            out, exp, rtol=0, atol=2e-5 * max(1., np.abs(exp).max()))


@pytest.mark.parametrize('mode', ['avg', 'max'])
@pytest.mark.parametrize('bins', [1, 3, 5, 12])
def test_adaptive_pool(mode, bins, tmp_path):
    pool = layers.AdaptivePool2D(bins, mode)
    rng = np.random.RandomState(0)
    # larger than, equal to and smaller than the number of bins
    inputs = [
        rng.randn(2, 4, h, w).astype('float32')
        for h, w in [(17, 29), (bins, 2 * bins), (24, 7)]
    ]
    reference = getattr(paddle.nn.functional, 'adaptive_%s_pool2d' % mode)
    expected = [reference(paddle.to_tensor(x), bins).numpy() for x in inputs]
    for x, exp in zip(inputs, expected):
        np.testing.assert_array_equal(pool(paddle.to_tensor(x)).numpy(), exp)
    outputs = run_exported(pool, tmp_path, inputs, [None, 4, None, None])
    for out, exp in zip(outputs, expected):
        np.testing.assert_allclose(out, exp, rtol=0, atol=1e-6)


def test_maskformer_returns_every_image_of_a_batch():
    paddle.seed(0)
    net = MaskFormer(
            5, swin_transformer.SwinTransformer_tiny_patch4_window7_224_maskformer())
    net.eval()
    x = paddle.rand([2, 3, 64, 96])
    with paddle.no_grad():
        both = net(x)[0].numpy()
        single = [net(x[i:i + 1])[0].numpy() for i in range(2)]
    assert both.shape == (2, 5, 64, 96)
    np.testing.assert_allclose(both, np.concatenate(single), atol=1e-5)


def test_canny_edges_are_those_of_cv2():
    rng = np.random.RandomState(0)
    noise = rng.randint(0, 256, (90, 120, 3)).astype('uint8')
    images = [
        noise, cv2.GaussianBlur(noise, (0, 0), 2) * 3,
        cv2.GaussianBlur(noise, (0, 0), 5) * 5, np.zeros_like(noise),
        cv2.circle(np.zeros_like(noise), (60, 45), 30, (255, 40, 90), 2)
    ]
    for im in images:
        x = paddle.to_tensor(im.transpose(2, 0, 1)[None].astype('int32'))
        np.testing.assert_array_equal(
            gscnn.canny_edges(x, 10, 100).numpy()[0, 0] * 255, cv2.Canny(im, 10, 100))


class Canny(paddle.nn.Layer):
    def forward(self, x):
        return gscnn.canny_edges(x.astype('int32'), 10, 100)


class DeformAttn(paddle.nn.Layer):
    """MSDeformAttn on one level, as ViT-Adapter's injectors use it."""

    def __init__(self):
        super().__init__()
        self.attn = msda.MSDeformAttn(16, n_levels=1, n_heads=2, n_points=2)
        self.attn.sampling_offsets.bias.set_value(
            paddle.linspace(-2, 2, self.attn.sampling_offsets.bias.shape[0]))

    def forward(self, x):
        query = x.flatten(2).transpose([0, 2, 1])
        points = paddle.full([1, 48, 1, 2], .4)
        return self.attn(query, points, query,
                         paddle.to_tensor([[6, 8]]), paddle.to_tensor([0]))


@pytest.mark.parametrize('layer, shape, spec', [
    (Canny, (1, 3, 90, 120), [None, 3, None, None]),
    (DeformAttn, (1, 16, 6, 8), [1, 16, 6, 8]),
])
def test_onnx_runtime_gives_the_dygraph_output(layer, shape, spec, tmp_path):
    paddle2onnx = pytest.importorskip('paddle2onnx')
    ort = pytest.importorskip('onnxruntime')
    x = np.random.RandomState(0).rand(*shape).astype('float32') * 255
    net = layer()
    net.eval()
    with paddle.no_grad():
        expected = net(paddle.to_tensor(x)).numpy()
    path = str(tmp_path / 'm')
    paddle.jit.save(net, path, [paddle.static.InputSpec(spec, 'float32', 'x')])
    paddle2onnx.export(
        path + '.json', path + '.pdiparams', path + '.onnx', opset_version=17)
    session = ort.InferenceSession(
        path + '.onnx', providers=['CPUExecutionProvider'])
    out, = session.run(None, {'x': x})
    assert expected.std() > 0
    np.testing.assert_allclose(
        out, expected, rtol=0, atol=1e-5 * max(1., np.abs(expected).max()))


def naive_ms_deform_attn(value, shapes, starts, locations, weights):
    """The formula of the CUDA kernel, one sample at a time."""
    n, _, heads, c = value.shape
    _, queries, _, levels, points, _ = locations.shape
    out = np.zeros((n, queries, heads, c))
    for b, q, m, l, p in np.ndindex(n, queries, heads, levels, points):
        h, w = shapes[l]
        x = locations[b, q, m, l, p, 0] * w - 0.5
        y = locations[b, q, m, l, p, 1] * h - 0.5
        if not (-1 < x < w and -1 < y < h):
            continue
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        for yi, xi in ((y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)):
            if 0 <= yi < h and 0 <= xi < w:
                k = (1 - abs(x - xi)) * (1 - abs(y - yi))
                out[b, q, m] += k * weights[b, q, m, l, p] * \
                    value[b, starts[l] + yi * w + xi, m]
    return out.reshape(n, queries, heads * c)


def test_ms_deform_attn_without_the_compiled_op():
    rng = np.random.RandomState(0)
    shapes = np.array([[6, 9], [3, 5]])
    starts = np.array([0, 54])
    value = rng.randn(2, 69, 2, 4).astype('float32')
    # some of the samples fall outside the levels
    locations = rng.uniform(-0.3, 1.3, (2, 7, 2, 2, 4, 2)).astype('float32')
    weights = rng.rand(2, 7, 2, 2, 4).astype('float32')
    out = msda.ms_deform_attn_paddle(* [
        paddle.to_tensor(a) for a in (value, shapes, starts, locations, weights)
    ])
    np.testing.assert_allclose(
        out.numpy(),
        naive_ms_deform_attn(value, shapes, starts, locations, weights),
        atol=1e-5)


def test_ms_deform_attn_gradients():
    rng = np.random.RandomState(0)
    shapes, starts = np.array([[6, 9], [3, 5]]), np.array([0, 54])
    arrays = [
        rng.randn(1, 69, 2, 3), rng.uniform(-0.1, 1.1, (1, 3, 2, 2, 2, 2)),
        rng.rand(1, 3, 2, 2, 2)
    ]
    cotangent = rng.randn(1, 3, 6)

    def naive(value, locations, weights):
        return (naive_ms_deform_attn(value, shapes, starts, locations, weights) *
                cotangent).sum()

    tensors = [paddle.to_tensor(a, stop_gradient=False) for a in arrays]
    out = msda.ms_deform_attn_paddle(tensors[0],
                                     paddle.to_tensor(shapes),
                                     paddle.to_tensor(starts), *tensors[1:])
    (out * paddle.to_tensor(cotangent)).sum().backward()
    for k, tensor in enumerate(tensors):
        numeric = np.zeros(arrays[k].shape)
        # `value` is large: a part of it is enough
        for index in list(np.ndindex(*numeric.shape))[:100]:
            step = np.zeros(numeric.shape)
            step[index] = 1e-6
            low, high = list(arrays), list(arrays)
            low[k], high[k] = arrays[k] - step, arrays[k] + step
            numeric[index] = (naive(*high) - naive(*low)) / 2e-6
            assert abs(tensor.grad.numpy()[index] - numeric[index]) < 1e-6
        assert np.abs(numeric).max() > 0.1


@pytest.mark.parametrize('state', ['missing', 'broken'])
def test_ms_deform_attn_says_once_that_it_falls_back(state, tmp_path,
                                                     monkeypatch):
    from paddleseg.utils import logger
    messages = []
    monkeypatch.setattr(logger, 'warning', messages.append)
    if state == 'missing':
        monkeypatch.setitem(sys.modules, 'ms_deform_attn', None)
    else:
        (tmp_path / 'ms_deform_attn.py').write_text(
            "raise RuntimeError('undefined symbol')")
        monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.reload(msda)
        assert not messages  # nobody uses the operator yet
        for _ in range(2):
            msda.MSDeformAttn(16, n_levels=1, n_heads=2, n_points=2)
        assert len(messages) == 1 and 'ms_deform_attn' in messages[0]
        assert state == 'missing' or 'undefined symbol' in messages[0]
    finally:
        monkeypatch.undo()
        importlib.reload(msda)


def old_hrformer_name(key):
    """The name that a tensor of the current HRFormer had before `ConvBN`."""
    if '._conv.' not in key and '._batch_norm.' not in key:
        return key
    path, leaf = re.split(r'\._conv\.|\._batch_norm\.', key)
    path, last = path.rsplit('.', 1)
    is_bn = '._batch_norm.' in key
    if path.endswith('.mlp'):
        norm = {'fc1': 'norm1', 'dw3x3': 'norm2', 'fc2': 'norm3'}[last]
        last = norm if is_bn else last
    elif last.startswith('conv'):
        last = last.replace('conv', 'bn') if is_bn else last
    else:
        last = str(2 * int(last) + is_bn)
    return '.'.join([path, last, leaf])


@pytest.fixture(scope='module')
def old_hrformer():
    current = hrformer.HRFormer_small().state_dict()
    old = {old_hrformer_name('backbone.' + k): v for k, v in current.items()}
    old['head.conv1.weight'] = paddle.ones([2])
    return old, current


def test_old_hrformer_checkpoint_names(old_hrformer, tmp_path, capsys):
    from convert_hrformer_checkpoint import main, rename
    mlp = 'backbone.stage2.0.branches.0.0.mlp.'
    for old, new in (('norm1', 'fc1'), ('norm2', 'dw3x3'), ('norm3', 'fc2')):
        assert rename(mlp + old + '.bias') == mlp + new + '._batch_norm.bias'
        assert rename(mlp + new + '.weight') == mlp + new + '._conv.weight'
    old, current = old_hrformer
    changed = sum('backbone.' + k not in old for k in current)
    assert changed > 1000
    paddle.save(old, str(tmp_path / 'old'))
    main(str(tmp_path / 'old'), str(tmp_path / 'new'))
    new = paddle.load(str(tmp_path / 'new'))
    assert set(new) == {'backbone.' + k for k in current} | {'head.conv1.weight'}
    for k, v in current.items():
        np.testing.assert_array_equal(new['backbone.' + k].numpy(), v.numpy())
    assert '{} of {}'.format(changed, len(old)) in capsys.readouterr().out


@pytest.mark.parametrize('fault', [
    'no prefix', 'already converted', 'other model', 'missing', 'other shape'
])
def test_hrformer_converter_refuses(fault, old_hrformer, tmp_path):
    from convert_hrformer_checkpoint import main
    old, current = old_hrformer
    key = 'backbone.stage2.0.branches.0.0.mlp.norm1.weight'
    assert key in old
    state = {
        'no prefix': {k.replace('backbone.', '', 1): v for k, v in old.items()},
        'already converted': {'backbone.' + k: v for k, v in current.items()},
        'other model': SegNet(5).state_dict(),
        'missing': {k: v for k, v in old.items() if k != key},
        'other shape': dict(old, **{key: paddle.ones([7])}),
    }[fault]
    paddle.save(state, str(tmp_path / 'old'))
    with pytest.raises(ValueError):
        main(str(tmp_path / 'old'), str(tmp_path / 'new'))
    assert not (tmp_path / 'new').exists()
