# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class AdaptivePool2D(nn.Layer):
    """
    nn.AdaptiveAvgPool2D / nn.AdaptiveMaxPool2D that can also be exported with
    dynamic H and W. ONNX has no adaptive pooling, and the bins of a run-time
    size cannot be written as the attributes of a pooling operator. The bins
    are rectangles, so pooling the rows and then the columns, one slice per
    bin, gives the same values.

    Args:
        output_size (int): Number of bins on each axis.
        mode (str): 'avg' or 'max'.
    """

    def __init__(self, output_size, mode):
        super().__init__()
        assert mode in ('avg', 'max'), "mode should be 'avg' or 'max'."
        self.output_size = output_size
        self.mode = mode

    def _pool_axis(self, x, axis, size):
        n = self.output_size
        reduce = paddle.mean if self.mode == 'avg' else paddle.max
        bins = []
        for i in range(n):
            start, end = i * size // n, ((i + 1) * size + n - 1) // n
            part = x[:, :, start:end] if axis == 2 else x[:, :, :, start:end]
            bins.append(reduce(part, axis=axis, keepdim=True))
        return paddle.concat(bins, axis=axis)

    def forward(self, x):
        h, w = x.shape[2:]
        if isinstance(h, int) and isinstance(w, int):
            # a list: to_static training fails on an int once the shape changes
            output_size = [self.output_size] * 2
            if self.mode == 'avg':
                return F.adaptive_avg_pool2d(x, output_size)
            return F.adaptive_max_pool2d(x, output_size)
        return self._pool_axis(self._pool_axis(x, 2, h), 3, w)
