# Variant of pc/conv_layer.py used by the scripts in this folder.
# Differences from pc/conv_layer.py: `layout` defaults to 0, the hash vectors are
# trainable (use_trec = 1), and recording of r_t / analytic-model statistics is off.

from torch import nn
import torch
import torch.nn.functional as F
import collections.abc
from itertools import repeat
try:
    import trec as _C  # CUDA extension built by pc/setup.py (conv_type -1 / 42)
except ImportError:
    _C = None

print_rc = False
print_m_square_product_w_square = False # for printing rc
print_detailed_m_square_product_w_square = False

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse

_pair = _ntuple(2)


class Conv2d_TREC_Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights, bias, random_vectors, stride, padding, 
                param_L, param_H, is_training, layer, sigma, alpha, do_bias=True):
        outputs = _C.conv_deep_reuse_forward(inputs, weights, bias, random_vectors,
                                            padding[0], padding[1], stride[0], stride[1], 
                                            param_L, param_H, do_bias, is_training, print_rc)

        if is_training:
            _, inputCentroids, vector_index, vector_ids, buckets_count, buckets_index, buckets_index_inv, input_row  = outputs
            variables = [input_row, inputCentroids, vector_index, vector_ids, buckets_count, buckets_index, buckets_index_inv, random_vectors, weights]
            ctx.save_for_backward(*variables)
            ctx.mark_non_differentiable(inputCentroids, vector_index, vector_ids, buckets_count, buckets_index, buckets_index_inv)
            ctx.stride = stride
            ctx.padding = padding
            ctx.layer = layer
            ctx.H = param_H
            ctx.alpha = alpha
            ctx.sigma = sigma
            ctx.do_bias = do_bias
            ctx.input_height = inputs.size()[2]
            ctx.input_width = inputs.size()[3]
        return outputs[0]

    @staticmethod
    def backward(ctx, gradOutput):
        input_row, inputCentroids, vector_index, vector_ids, buckets_count, buckets_index, buckets_index_inv, random_vectors, weights = ctx.saved_tensors
        stride_height, stride_width = ctx.stride
        padding_height, padding_width = ctx.padding
        grads = _C.conv_deep_reuse_backward(input_row, inputCentroids, weights, 
                                            gradOutput, vector_index, vector_ids, buckets_count, 
                                            buckets_index, buckets_index_inv, random_vectors,
                                            ctx.input_height, ctx.input_width,
                                            padding_height, padding_width, 
                                            stride_height, stride_width, 
                                            ctx.H, ctx.alpha, ctx.sigma, ctx.do_bias)

        if ctx.do_bias:
            gradInput, gradWeight, gradBias, gradHash2 = grads
        else:
            gradInput, gradWeight, gradHash2 = grads
            gradBias = None
        return gradInput, gradWeight, gradBias, gradHash2, None, None, None, None, None, None, None, None, None, None, None

m_square_product_w_square = []
sum_nonzero_counts = 0
total_vectors = 0
tmp_rc = 0

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

class Conv2d_TREC(nn.modules.conv._ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, 
                    param_L, param_H, layer, layout=0, tiling_factor=2, padding=0, stride=1, groups=1, 
                    alpha=10000, k=5.0, bias=True, random_vectors=None):
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        self.param_L = param_L
        self.param_H = param_H
        self.layer = layer
        self.sigma = 1.0 / pow(2, param_H) / k
        self.alpha = alpha
        self.do_bias = bias

        self.layout = layout
        self.tiling_factor = tiling_factor

        super(Conv2d_TREC, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation=_pair(1),
            transposed=False, output_padding=_pair(0), groups=1, bias=True, padding_mode='zeros')

        use_trec = 1 # 0 - original TREC; 1 - learning with layout; 2 - no random vector parameter

        if use_trec == 0: # original TREC (for both training and inference)
            self.random_vectors = nn.Parameter(torch.randn((param_L, param_H)).cuda())
        elif use_trec == 1: # learning with layout (for both training and inference)
            self.random_vectors = nn.Parameter(default(random_vectors, (torch.randn((param_H, param_L)).cuda())))
        else: # no random vector parameter
            self.random_vectors = (torch.randn((param_L, param_H)).cuda())
            self.random_vectors = (torch.randn((param_H, param_L)).cuda())

        self.hash_weights = torch.randn(self.param_H, self.param_L).cuda()
        self.base_weights = torch.pow(2, torch.arange(self.param_H - 1, -1, -1)).to(float).cuda()

    def transform_batch(self, im2col):

        batch_size = im2col.size(0)

        # (50, 20, 100, 32) (num_matrices, batch size, H x W, channels)
        # num_matrices plays the role of the batch dimension of the batched matmul
        out_unf = im2col
        vectors = out_unf.float()

        hash_weights = self.random_vectors  # (H, L)

        hashed_im2col = F.linear(out_unf, hash_weights)
        hashed_im2col = torch.sign(hashed_im2col)
        hashed_im2col = ((hashed_im2col + 1) // 2).to(float)

        categories = F.linear(hashed_im2col, self.base_weights)

        src = vectors.reshape(batch_size, -1, vectors.size(-1)).cuda()

        ###### Count rc
        if print_m_square_product_w_square and self.training == False:
            sub_matrix_id = 0
            # (50, 20, 100) (num_matrices, batch size, H x W)
            this_batch_sum_nonzero_counts = 0
            this_batch_total_vectors = 0

            for vector in categories.reshape(batch_size, -1): # Here batch size is num_matrices in effect

                counts = torch.bincount(vector.flatten().to(int))
                nonzero_counts = torch.nonzero(counts)

                num_nonzero_counts = len(nonzero_counts)
                global sum_nonzero_counts
                global total_vectors
                this_batch_sum_nonzero_counts += num_nonzero_counts
                this_batch_total_vectors += vector.size(0)

                if print_detailed_m_square_product_w_square == True:
                    m_square = torch.sum(counts ** 2)

                    corresponding_weights = self.weight.view(self.weight.size(0), -1)[ : , sub_matrix_id * self.param_L : (sub_matrix_id + 1) * self.param_L]
                    w_square = torch.sum(corresponding_weights ** 2)

                    global m_square_product_w_square
                    m_square_product_w_square.append((m_square * w_square).item())

            sum_nonzero_counts += this_batch_sum_nonzero_counts
            total_vectors += this_batch_total_vectors

            global tmp_rc 
            tmp_rc = 1.0 * this_batch_sum_nonzero_counts / this_batch_total_vectors

        index = categories.reshape(batch_size, -1, 1).expand(-1, -1, vectors.size(-1)).to(int)

        average_per_category = torch.zeros(batch_size, pow(2, self.param_H), self.param_L).cuda()

        average_per_category.scatter_reduce_(1, index, src, reduce="mean", include_self=False)

        reconstructed_matrix = torch.gather(average_per_category, 1, index).reshape(vectors.size(0), vectors.size(1), vectors.size(2), -1)

        return reconstructed_matrix

    def forward(self, inputs):

        conv_type = 10 #

        if conv_type == 0: # original convolution
            out = F.conv2d(inputs, self.weight)
            return out

        elif conv_type == 10: # TREC convolution with batching

            input_size = [inputs.size()[2], inputs.size()[3]]

            inp_unf = F.unfold(inputs, kernel_size=self.kernel_size, padding=self.padding, stride=self.stride)

            layout_type = self.layout

            if layout_type == 0: # original deep reuse layout (C first)
                im2col = inp_unf.transpose(1, 2)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)

                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                # The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

            elif layout_type == 20: # (WH)CK2 layout 0-2
                im2col = inp_unf.transpose(1, 2)

                im2col = im2col.reshape(im2col.size(0), 10, 10, -1)
                im2col = im2col.permute(0, 2, 1, 3).reshape(inp_unf.size(0), -1, im2col.size(3))

                # split into sub matrices (length: L), (num_matrices, batch_size, HxW, L)
                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)

                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                #### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), 10, 10, -1)
                out_unf = out_unf.permute(0, 2, 1, 3).reshape(inp_unf.size(0), inp_unf.size(2), -1)

            elif layout_type == 1: # horizontal reuse (paper Sec. 3.4): sub-vectors are column segments of the im2col matrix
                im2col = inp_unf

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)

                # back to the im2col row layout
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.transpose(1, 2)

            elif layout_type == 2: # K^2 first
                im2col = inp_unf.transpose(1, 2)

                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 1, 3, 4, 2).reshape(inp_unf.size(0), inp_unf.size(2), inp_unf.size(1))

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                # back to the im2col row layout
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.kernel_size[0], self.kernel_size[1], self.in_channels)
                out_unf = out_unf.permute(0, 1, 4, 2, 3).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == 22: # (WH)K2C layout 2-2
                im2col = inp_unf.transpose(1, 2)

                im2col = im2col.reshape(im2col.size(0), 10, 10, self.in_channels, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 2, 1, 4, 5, 3).reshape(inp_unf.size(0), inp_unf.size(2), inp_unf.size(1))

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                #### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.car((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), 10, 10, self.kernel_size[0], self.kernel_size[1], self.in_channels)
                out_unf = out_unf.permute(0, 2, 1, 5, 3, 4).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == 3: # tCK2 (t = 2)
                im2col = inp_unf.transpose(1, 2)

                im2col = im2col.reshape(im2col.size(0), im2col.size(1)//2, 2, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1) // 2, -1, 2)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), -1)

            elif layout_type == 32: # WHCK2t
                im2col = inp_unf.transpose(1, 2)

                # transpose W and H
                im2col = im2col.reshape(im2col.size(0), 10, 10, -1)
                im2col = im2col.permute(0, 2, 1, 3).reshape(inp_unf.size(0), -1, im2col.size(3))

                # tiling
                im2col = im2col.reshape(im2col.size(0), im2col.size(1)//2, 2, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                # restore tiling
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1) // 2, -1, 2)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), -1)

                # restore back W and H
                out_unf = out_unf.reshape(im2col.size(0), 10, 10, -1)
                out_unf = out_unf.permute(0, 2, 1, 3).reshape(inp_unf.size(0), inp_unf.size(2), -1)

            elif layout_type == -3: # weird tCK2
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1)//2, 2, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), inp_unf.size(1))

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1) // 2, 2, -1)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

            elif layout_type == 4: # K2Ct The L for type 4 is essentially L//2 for type 2
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1) // self.tiling_factor, self.tiling_factor, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### K^2 first
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels, self.kernel_size[0], self.kernel_size[1], self.tiling_factor)
                im2col = im2col.permute(0, 1, 3, 4, 2, 5).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### split to L submatrices
                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                #### restore K^2
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.kernel_size[0], self.kernel_size[1], self.in_channels, self.tiling_factor)
                out_unf = out_unf.permute(0, 1, 4, 2, 3, 5).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### restore t
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), -1, self.tiling_factor)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), -1)

            elif layout_type == -4: # tK2C (t = 2) but still 1600 row length
                #### get t
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1)//2, 2, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), inp_unf.size(1))

                #### K^2 first
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 1, 3, 4, 2).reshape(inp_unf.size(0), inp_unf.size(2), inp_unf.size(1))

                #### split to L submatrices
                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                #### restore K^2
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.kernel_size[0], self.kernel_size[1], self.in_channels)
                out_unf = out_unf.permute(0, 1, 4, 2, 3).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### restore t
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1) // 2, -1, 2)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == 42: # WHK2Ct
                im2col = inp_unf.transpose(1, 2)

                # transpose W and H
                im2col = im2col.reshape(im2col.size(0), 10, 10, -1)
                im2col = im2col.permute(0, 2, 1, 3).reshape(inp_unf.size(0), -1, im2col.size(3))

                # tiling
                im2col = im2col.reshape(im2col.size(0), im2col.size(1)//2, 2, -1)
                im2col = im2col.permute(0, 1, 3, 2).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### K^2 first
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels, self.kernel_size[0], self.kernel_size[1], self.tiling_factor)
                im2col = im2col.permute(0, 1, 3, 4, 2, 5).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### split to L submatrices
                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                #### restore K^2
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.kernel_size[0], self.kernel_size[1], self.in_channels, self.tiling_factor)
                out_unf = out_unf.permute(0, 1, 4, 2, 3, 5).reshape(inp_unf.size(0), im2col.size(1), -1)

                #### restore t
                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), -1, self.tiling_factor)
                out_unf = out_unf.permute(0, 1, 3, 2).reshape(inp_unf.size(0), inp_unf.size(2), -1)

                # restore back W and H
                out_unf = out_unf.reshape(im2col.size(0), 10, 10, -1)
                out_unf = out_unf.permute(0, 2, 1, 3).reshape(inp_unf.size(0), inp_unf.size(2), -1)

            elif layout_type == 8: # CK2c8
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels // 8, 8, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 1, 2, 4, 5, 3).reshape(inp_unf.size(0), im2col.size(1), -1)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.in_channels // 8, self.kernel_size[0], self.kernel_size[1], 8)
                out_unf = out_unf.permute(0, 1, 2, 5, 3, 4).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == 84: # CK2c4
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels // 4, 4, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 1, 2, 4, 5, 3).reshape(inp_unf.size(0), im2col.size(1), -1)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.in_channels // 4, self.kernel_size[0], self.kernel_size[1], 4)
                out_unf = out_unf.permute(0, 1, 2, 5, 3, 4).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == 816: # CK2c16
                im2col = inp_unf.transpose(1, 2)
                im2col = im2col.reshape(im2col.size(0), im2col.size(1), self.in_channels // 16, 16, self.kernel_size[0], self.kernel_size[1])
                im2col = im2col.permute(0, 1, 2, 4, 5, 3).reshape(inp_unf.size(0), im2col.size(1), -1)

                im2col_matrices = im2col[:, :, : int(im2col.size(-1) / self.param_L) * self.param_L].reshape(im2col.size(0), im2col.size(1), -1, self.param_L).permute(2, 0, 1, 3)
                out_unf = self.transform_batch(im2col_matrices)
                out_unf = out_unf.permute(1, 2, 0, 3).reshape(im2col.size(0), im2col.size(1), -1)
                ##### The remaining
                if im2col.size(-1) % self.param_L != 0:
                    out_unf = torch.cat((out_unf, im2col[:, :, im2col.size(-1) // self.param_L * self.param_L : im2col.size(-1)]), dim = 2)

                out_unf = out_unf.reshape(im2col.size(0), im2col.size(1), self.in_channels // 16, self.kernel_size[0], self.kernel_size[1], 16)
                out_unf = out_unf.permute(0, 1, 2, 5, 3, 4).reshape(inp_unf.size(0), im2col.size(1), -1)

            elif layout_type == -1: # original im2col
                out_unf = inp_unf.transpose(1, 2)

            # [n_matrices, B, H x W, L]

            out_unf = out_unf.matmul(self.weight.view(self.weight.size(0), -1).t()).transpose(1, 2)

            out = F.fold(out_unf, output_size=((input_size[0] - self.kernel_size[0] + 2 * self.padding[0]) // self.stride[0] + 1, (input_size[1] - self.kernel_size[1] + 2 * self.padding[1]) // self.stride[1] + 1), kernel_size=(1, 1)) #
            return out

        elif conv_type == -1 : # deep reuse (cuda)

            random_vectors = (torch.randn((self.param_L, self.param_H)).cuda())

            return Conv2d_TREC_Function.apply(inputs, self.weight, self.bias, random_vectors, self.stride, self.padding,
                                self.param_L, self.param_H, self.training, self.layer, self.sigma, self.alpha, self.do_bias)

        elif conv_type == 42 : # trec
            return Conv2d_TREC_Function.apply(inputs, self.weight, self.bias, self.random_vectors, self.stride, self.padding,
                                self.param_L, self.param_H, self.training, self.layer, self.sigma, self.alpha, self.do_bias)