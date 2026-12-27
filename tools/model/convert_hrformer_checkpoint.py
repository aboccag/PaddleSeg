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
"""
Rename the tensors of the published `ocrnet_hrformer_small_cityscapes_1024x512_80k`
checkpoint, saved before HRFormer grouped its convolutions and batch norms in
`layers.ConvBN`: `set_dict` leaves two thirds of the current model at random.
No value is changed. A file that is not such a checkpoint is refused: nothing to
rename, or a backbone that does not fit HRFormer_small.

    python tools/model/convert_hrformer_checkpoint.py old.pdparams new.pdparams
"""

import os
import re
import sys

import paddle

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from paddleseg.models.backbones.hrformer import HRFormer_small


def _conv_bn(prefix, leaf, is_conv):
    return '{}.{}.{}'.format(prefix, '_conv' if is_conv else '_batch_norm', leaf)


def rename(key):
    """The current name of a tensor of the old checkpoint."""
    if not key.startswith('backbone.') or '._conv.' in key or '._batch_norm.' in key:
        return key
    path, leaf = key.rsplit('.', 1)

    # conv1 + bn1, and mlp.{fc1,dw3x3,fc2} + mlp.norm{1,2,3}
    m = re.fullmatch(r'(.*\.mlp)\.(fc1|dw3x3|fc2|norm[123])', path)
    if m:
        name = {'norm1': 'fc1', 'norm2': 'dw3x3', 'norm3': 'fc2'}.get(m[2], m[2])
        return _conv_bn(m[1] + '.' + name, leaf, not m[2].startswith('norm'))
    m = re.fullmatch(r'(backbone(?:\.layer1\.\d+)?)\.(conv|bn)(\d)', path)
    if m:
        return _conv_bn(m[1] + '.conv' + m[3], leaf, m[2] == 'conv')

    # nn.Sequential(conv, bn[, conv, bn]): two entries became one
    m = re.fullmatch(r'(.*\.(?:downsample|transition\d|fuse_layers)(?:\.\d+)*)\.(\d+)',
                     path)
    if m:
        index = int(m[2])
        return _conv_bn('{}.{}'.format(m[1], index // 2), leaf, index % 2 == 0)
    return key


def convert(state_dict):
    new = {rename(k): v for k, v in state_dict.items()}
    if len(new) != len(state_dict):
        raise ValueError('Two tensors of the checkpoint get the same new name.')
    return new


def check_backbone(state_dict):
    """Raise unless the `backbone.` tensors are exactly those of HRFormer_small."""
    expected = {
        'backbone.' + k: list(v.shape)
        for k, v in HRFormer_small().state_dict().items()
    }
    found = {
        k: list(v.shape)
        for k, v in state_dict.items() if k.startswith('backbone.')
    }
    wrong = sorted(k for k in expected.keys() | found.keys()
                   if expected.get(k) != found.get(k))
    if wrong:
        raise ValueError(
            '{} backbone tensors do not fit HRFormer_small, first {}: shape {} '
            'in the file, {} in the model.'.format(
                len(wrong), wrong[0], found.get(wrong[0]),
                expected.get(wrong[0])))


def main(old_path, new_path):
    old = paddle.load(old_path)
    renamed = sum(rename(k) != k for k in old)
    if not renamed:
        raise ValueError(
            'Nothing to rename in {}: it is already converted, or it is not a '
            'whole OCRNet HRFormer checkpoint.'.format(old_path))
    new = convert(old)
    check_backbone(new)
    paddle.save(new, new_path)
    print('{} of {} tensors renamed, written to {}'.format(
        renamed, len(old), new_path))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
