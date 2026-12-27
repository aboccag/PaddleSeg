# This file is heavily based on https://github.com/czczup/ViT-Adapter
import math
import warnings

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from paddleseg.cvlibs import param_init
from paddleseg.cvlibs.param_init import constant_init, xavier_uniform
from paddleseg.utils import logger

try:
    # The compiled CUDA operator, faster to train with:
    # https://paddleseg.bj.bcebos.com/dygraph/customized_ops/ms_deform_attn.zip
    import ms_deform_attn
except Exception as e:  # not installed, or built for another Paddle
    ms_deform_attn = None
    _missing_op = '{}: {}'.format(type(e).__name__, e)
_warned = False


def _warn_missing_op():
    global _warned
    if ms_deform_attn is None and not _warned:
        _warned = True
        logger.warning(
            'The compiled operator `ms_deform_attn` cannot be used ({}). '
            'MSDeformAttn falls back to Paddle operators: same formula, slower.'
            .format(_missing_op))


def ms_deform_attn_paddle(value, spatial_shapes, level_start_index,
                          sampling_locations, attention_weights):
    """
    The compiled operator `ms_deform_attn` in Paddle operators: for each query
    and head, the weighted sum of the bilinear samples of `value`, zero outside
    each level.

    Args:
        value (Tensor): (N, \\sum_l H_l * W_l, n_heads, C)
        spatial_shapes (Tensor): (n_levels, 2), the (H_l, W_l)
        level_start_index (Tensor): (n_levels, )
        sampling_locations (Tensor): (N, Len_q, n_heads, n_levels, n_points, 2), (x, y) in [0, 1]
        attention_weights (Tensor): (N, Len_q, n_heads, n_levels, n_points)

    Returns:
        Tensor: (N, Len_q, n_heads * C)
    """
    _, _, n_heads, depth = value.shape
    _, len_q, _, n_levels, n_points, _ = sampling_locations.shape
    value = value.transpose([0, 2, 3, 1])  # N, n_heads, C, Len_in
    grids = (2 * sampling_locations - 1).transpose([0, 2, 1, 3, 4, 5])
    weights = attention_weights.transpose([0, 2, 1, 3, 4])

    output = 0.
    for level in range(n_levels):
        h, w = spatial_shapes[level, 0], spatial_shapes[level, 1]
        start = level_start_index[level]
        feat = value[:, :, :, start:start + h * w].reshape([-1, depth, h, w])
        grid = grids[:, :, :, level].reshape([-1, len_q, n_points, 2])
        sampled = F.grid_sample(
            feat,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False)  # N * n_heads, C, Len_q, n_points
        weight = weights[:, :, :, level].reshape([-1, 1, len_q, n_points])
        output = output + (sampled * weight).sum(-1)
    return output.reshape([-1, n_heads * depth, len_q]).transpose([0, 2, 1])


class MSDeformAttn(nn.Layer):

    def __init__(self,
                 d_model=256,
                 n_levels=4,
                 n_heads=8,
                 n_points=4,
                 ratio=1.0):
        """Multi-Scale Deformable Attention Module.
        
        Args:
            d_model(int, optional): The hidden dimension. Default: 256
            n_levels(int, optional): The number of feature levels. Default: 4
            n_heads(int, optional): The number of attention heads. Default: 8
            n_points(int, optional): The number of sampling points per attention head per feature level. Default: 4
            ratio (float, optional): The ratio of channels for Linear. Default: 1.0
        """
        super().__init__()
        _warn_missing_op()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads, '
                             'but got {} and {}'.format(d_model, n_heads))
        _d_per_head = d_model // n_heads
        # you'd better set _d_per_head to a power of 2
        # which is more efficient in our CUDA implementation
        if not self._is_power_of_2(_d_per_head):
            warnings.warn("You'd better set d_model in MSDeformAttn to make "
                          'the dimension of each attention head a power of 2 '
                          'which is more efficient in our CUDA implementation.')

        self.im2col_step = 64
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.ratio = ratio

        self.sampling_offsets = nn.Linear(d_model,
                                          n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model,
                                           n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, int(d_model * ratio))
        self.output_proj = nn.Linear(int(d_model * ratio), d_model)

        self._reset_parameters()

    @staticmethod
    def _is_power_of_2(n):
        if (not isinstance(n, int)) or (n < 0):
            raise ValueError(
                'invalid input for _is_power_of_2: {} (type: {})'.format(
                    n, type(n)))
        return (n & (n - 1) == 0) and n != 0

    def _reset_parameters(self):
        constant_init(self.sampling_offsets.weight, value=0.)
        thetas = paddle.arange(self.n_heads,
                               dtype='float32') * (2.0 * math.pi / self.n_heads)
        grid_init = paddle.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).reshape(
                         [self.n_heads, 1, 1,
                          2]).tile([1, self.n_levels, self.n_points, 1])
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1

        grid_init = grid_init.reshape([-1])
        self.sampling_offsets.bias = self.create_parameter(
            shape=grid_init.shape,
            default_initializer=paddle.nn.initializer.Assign(grid_init))
        self.sampling_offsets.bias.stop_gradient = True

        constant_init(self.attention_weights.weight, value=0.)
        constant_init(self.attention_weights.bias, value=0.)
        xavier_uniform(self.value_proj.weight)
        constant_init(self.value_proj.bias, value=0.)
        xavier_uniform(self.output_proj.weight)
        constant_init(self.output_proj.bias, value=0.)

    def forward(self,
                query,
                reference_points,
                input_flatten,
                input_spatial_shapes,
                input_level_start_index,
                input_padding_mask=None):
        """
        Args:
            query:                       (N, Length_{query}, C)
            reference_points:            (N, Length_{query}, n_levels, 2), range in [0, 1], top-left (0,0), bottom-right (1, 1), including padding area
                                            or (N, Length_{query}, n_levels, 4), add additional (w, h) to form reference boxes
            input_flatten:               (N, \sum_{l=0}^{L-1} H_l \cdot W_l, C)
            input_spatial_shapes:        (n_levels, 2), [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
            input_level_start_index:     (n_levels, ), [0, H_0*W_0, H_0*W_0+H_1*W_1, H_0*W_0+H_1*W_1+H_2*W_2, ..., H_0*W_0+H_1*W_1+...+H_{L-1}*W_{L-1}]
            input_padding_mask:          (N, \sum_{l=0}^{L-1} H_l \cdot W_l), True for padding elements, False for non-padding elements

        Returns:
            output                     (N, Length_{query}, C)
        """

        def masked_fill(x, mask, value):
            y = paddle.full(x.shape, value, x.dtype)
            return paddle.where(mask, y, x)

        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] *
                input_spatial_shapes[:, 1]).sum() == Len_in

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = masked_fill(value, input_padding_mask[..., None], float(0))

        value = value.reshape([
            N, Len_in, self.n_heads,
            int(self.ratio * self.d_model) // self.n_heads
        ])
        sampling_offsets = self.sampling_offsets(query).reshape(
            [N, Len_q, self.n_heads, self.n_levels, self.n_points, 2])
        attention_weights = self.attention_weights(query).reshape(
            [N, Len_q, self.n_heads, self.n_levels * self.n_points])
        attention_weights = F.softmax(attention_weights, -1).\
            reshape([N, Len_q, self.n_heads, self.n_levels, self.n_points])

        if reference_points.shape[-1] == 2:
            # (w, h) per level. Not a stack of two slices: Paddle2ONNX drops a
            # dimension when it stacks tensors of shape [1] (one level).
            offset_normalizer = paddle.concat(
                [input_spatial_shapes[..., 1:], input_spatial_shapes[..., :1]],
                -1).astype('float32')
            sampling_locations = reference_points[:, :, None, :, None, :] \
                                 + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                                 + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
        else:
            raise ValueError(
                'Last dim of reference_points must be 2 or 4, but get {} instead.'
                .format(reference_points.shape[-1]))
        if ms_deform_attn is not None:
            output = ms_deform_attn.ms_deform_attn(value, input_spatial_shapes,
                                                   input_level_start_index,
                                                   sampling_locations,
                                                   attention_weights,
                                                   self.im2col_step)
        else:
            output = ms_deform_attn_paddle(value, input_spatial_shapes,
                                           input_level_start_index,
                                           sampling_locations,
                                           attention_weights)
        output = self.output_proj(output)
        return output
