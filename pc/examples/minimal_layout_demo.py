# Run Conv2d_TREC (pure-PyTorch path, conv_type = 10) for several layout IDs on random input.
# For each layout it prints the output shape, the error against F.conv2d with the same weights,
# the redundancy ratio r_t = 1 - #centroids / #vectors and the mean analytic-model statistic
# (sum_i m_i^2) * ||W_k||_F^2, and checks that the layout's reorder and restore steps undo each
# other (clustering replaced by the identity). The geometry is CifarNet conv2 (64 -> 64 channels,
# 5x5 kernel, 14x14 input, 10x10 output). conv_layer.py moves tensors with .cuda(); on a CPU-only
# machine Tensor.cuda is made a no-op in this process (use --cuda on a GPU).
#
# Usage: python pc/examples/minimal_layout_demo.py [--layouts 0,1,2,...] [--L 10] [--H 10]
#        [--batch 4] [--seed 0] [--pc-dir PATH]

import argparse
import contextlib
import io
import os
import sys

import torch
import torch.nn.functional as F

DEFAULT_LAYOUTS = "-1,0,1,2,20,22,3,32,4,42,8,84,816"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layouts", default=DEFAULT_LAYOUTS)
    p.add_argument("--L", type=int, default=10, help="sub-vector length L")
    p.add_argument("--H", type=int, default=10, help="number of hash bits H (<= 2^H clusters per sub-matrix)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cuda", action="store_true", help="run on GPU, keep .cuda() calls")
    p.add_argument("--pc-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
                   help="directory that contains conv_layer.py (default: pc/)")
    args = p.parse_args()

    if not args.cuda:
        torch.Tensor.cuda = lambda self, *a, **k: self  # CPU-only demo, see header
    sys.path.insert(0, os.path.abspath(args.pc_dir))
    with contextlib.redirect_stdout(io.StringIO()):
        import conv_layer as cl  # noqa: E402

    torch.manual_seed(args.seed)
    dev = "cuda" if args.cuda else "cpu"
    cin, cout, k, hw = 64, 64, 5, 14
    x = torch.randn(args.batch, cin, hw, hw, device=dev)

    print("conv_layer.py: %s" % os.path.abspath(cl.__file__))
    print("torch %s | input %s | Conv2d_TREC(%d, %d, k=%d), L=%d, H=%d"
          % (torch.__version__, tuple(x.shape), cin, cout, k, args.L, args.H))
    print("%7s | %-16s | %10s | %10s | %8s | %12s | %s" % (
        "layout", "output shape", "max|err|", "rel.err", "r_t", "mean m2w2", "round-trip vs F.conv2d"))

    for lay in [int(s) for s in args.layouts.split(",")]:
        with contextlib.redirect_stdout(io.StringIO()):
            layer = cl.Conv2d_TREC(cin, cout, k, args.L, args.H, 1, lay).to(dev).eval()
        ref = F.conv2d(x, layer.weight, None, layer.stride, layer.padding)  # conv_type 10 adds no bias

        # 1. reuse run
        cl.sum_nonzero_counts, cl.total_vectors = 0, 0
        cl.m_square_product_w_square.clear()
        try:
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                out = layer(x)
        except Exception as e:  # report and continue with the next layout
            print("%7d | ERROR in reuse run: %s: %s" % (lay, type(e).__name__, e))
            continue
        err = (out - ref).abs().max().item()
        rel = ((out - ref).norm() / ref.norm()).item()
        rt = 1.0 - cl.sum_nonzero_counts / cl.total_vectors if cl.total_vectors else float("nan")
        m2w2 = (sum(cl.m_square_product_w_square) / len(cl.m_square_product_w_square)
                if cl.m_square_product_w_square else float("nan"))

        # 2. round-trip check (clustering -> identity on this instance only)
        layer.transform_batch = lambda im2col: im2col
        try:
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                out_id = layer(x)
            ok = out_id.shape == ref.shape and torch.allclose(out_id, ref, rtol=1e-4, atol=1e-4)
            rt_msg = "OK" if ok else "MISMATCH (max|err| = %.3g)" % (out_id - ref).abs().max().item()
        except Exception as e:
            rt_msg = "ERROR: %s" % type(e).__name__

        print("%7d | %-16s | %10.4g | %10.4g | %8.4f | %12.4g | %s" % (
            lay, str(tuple(out.shape)), err, rel, rt, m2w2, rt_msg))


if __name__ == "__main__":
    main()
