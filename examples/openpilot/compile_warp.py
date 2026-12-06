"""Compile perspective warps for NV12 frames."""
import argparse, pickle
from typing import NamedTuple
import numpy as np
from tinygrad import Tensor, Device, Context, TinyJit, dtypes
from tinygrad.codegen.compile import lower_and_compile
from examples.openpilot.helpers import allocate_inputs, benchmark, make_retargetable


class NV12Frame(NamedTuple):
  width: int
  height: int
  stride: int
  y_height: int
  uv_height: int
  size: int


def parse_frame(value): return NV12Frame(*map(int, value.split(',')))

def parse_size(value): return tuple(map(int, value.lower().split('x')))


def warp_perspective_tinygrad(src_flat, M_inv, dst_shape, src_shape, stride_pad, border_fill_val=None):
  w_dst, h_dst = dst_shape
  h_src, w_src = src_shape

  x = Tensor.arange(w_dst).reshape(1, w_dst).expand(h_dst, w_dst).reshape(-1)
  y = Tensor.arange(h_dst).reshape(h_dst, 1).expand(h_dst, w_dst).reshape(-1)

  # inline 3x3 matmul as elementwise to avoid reduce op (enables fusion with gather)
  src_x = M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]
  src_y = M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]
  src_w = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]

  src_x = src_x / src_w
  src_y = src_y / src_w

  x_round = Tensor.round(src_x)
  y_round = Tensor.round(src_y)
  x_nn_clipped = x_round.clip(0, w_src - 1).cast('int')
  y_nn_clipped = y_round.clip(0, h_src - 1).cast('int')
  idx = y_nn_clipped * (w_src + stride_pad) + x_nn_clipped
  sampled = src_flat[idx]

  if border_fill_val is None:
    return sampled

  in_bounds = ((x_round >= 0) & (x_round <= w_src - 1) &
               (y_round >= 0) & (y_round <= h_src - 1)).cast(sampled.dtype)
  return sampled * in_bounds + Tensor(border_fill_val, dtype=sampled.dtype) * (1 - in_bounds)


def make_frame_prepare(nv12: NV12Frame, model_w, model_h):
  cam_w, cam_h, stride, y_height, _, _ = nv12
  uv_offset = stride * y_height
  hw_h, hw_w = model_h // 2, model_w // 2

  def frame_prepare_tinygrad(input_frame, M_inv):
    M_inv = M_inv.to(Device.DEFAULT).realize()
    c = Tensor.arange(6).reshape(6, 1, 1)
    ry = Tensor.arange(hw_h).reshape(1, hw_h, 1)
    rx = Tensor.arange(hw_w).reshape(1, 1, hw_w)
    is_uv = c >= 4
    # Y sub-planes c=0..3 map to (dx, dy) = (c//2, c%2); UV planes c=4..5 share (2*rx, 2*ry) scaled by 0.5
    x = (rx * 2 + is_uv.where(0, c // 2)).cast(dtypes.float32)
    y = (ry * 2 + is_uv.where(0, c % 2)).cast(dtypes.float32)

    src_x = M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]
    src_y = M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]
    src_w = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]
    scale = is_uv.where(0.5, 1.0).cast(dtypes.float32)
    x_nn = ((src_x / src_w) * scale).round().clip(0.0, is_uv.where(cam_w // 2 - 1, cam_w - 1).cast(dtypes.float32)).cast(dtypes.int32)
    y_nn = ((src_y / src_w) * scale).round().clip(0.0, is_uv.where(cam_h // 2 - 1, cam_h - 1).cast(dtypes.float32)).cast(dtypes.int32)

    idx = is_uv.where(uv_offset + y_nn * stride + x_nn * 2 + (c - 4), y_nn * stride + x_nn)
    return input_frame[idx.expand(6, hw_h, hw_w)]
  return frame_prepare_tinygrad


def make_luma_warp(nv12:NV12Frame, width, height, border_fill=None):
  def warp(input_frame, M_inv):
    M_inv = M_inv.to(Device.DEFAULT).realize()
    return warp_perspective_tinygrad(input_frame[:nv12.height*nv12.stride], M_inv,
                                    (width, height), (nv12.height, nv12.width), nv12.stride-nv12.width,
                                    border_fill_val=border_fill).reshape(-1, height*width)
  return warp

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--frame', type=parse_frame, required=True, help='width,height,stride,y_height,uv_height,buffer_size')
  parser.add_argument('--warp-to', type=parse_size, required=True)
  parser.add_argument('--layout', choices=['luma', 'yuv420'], default='luma')
  parser.add_argument('--border-fill', type=int, help='luma outside the frame; omit to clamp coordinates')
  parser.add_argument('--frames', type=int, default=1, help='number of frames to warp together')
  parser.add_argument('--transform-device', help='device holding the transforms; defaults to DEV')
  parser.add_argument('--output', required=True)
  parser.add_argument('--benchmark-runs', type=int, default=20)
  parser.add_argument('--retargetable', action='store_true', help='output retargetable jit (requires recompilation when loading)')
  args = parser.parse_args()

  warp = make_luma_warp(args.frame, *args.warp_to, args.border_fill) if args.layout == 'luma' else make_frame_prepare(args.frame, *args.warp_to)
  prefix = () if args.frames == 1 else (args.frames,)
  specs = {'input_frame': (prefix + (args.frame.size,), np.dtype(np.uint8).str, Device.DEFAULT),
           'M_inv': (prefix + (3, 3), np.dtype(np.float32).str, args.transform_device or Device.DEFAULT)}

  def make_inputs(seed):
    rng = np.random.default_rng(seed)
    def initialize(views):
      views['input_frame'][:] = rng.integers(0, 256, views['input_frame'].shape, dtype=np.uint8)
      views['M_inv'][:] = rng.standard_normal(views['M_inv'].shape)*8
    return allocate_inputs(specs, initialize)

  @TinyJit(prune=True)
  def run(input_frame, M_inv):
    with Context(SPLIT_REDUCEOP=0):
      if args.frames == 1: return warp(input_frame, M_inv).realize()
      if args.layout == 'yuv420':
        out = Tensor.empty(args.frames, 6, args.warp_to[1] // 2, args.warp_to[0] // 2, dtype=dtypes.uint8, device=Device.DEFAULT)
        for i in range(args.frames): out[i].assign(warp(input_frame[i], M_inv[i]))
        return out.realize()
      return Tensor.stack(*(warp(input_frame[i], M_inv[i]) for i in range(args.frames))).realize()

  expected = benchmark(run, **(inputs:=make_inputs(42)))
  # capture jit
  for _ in range(2): np.testing.assert_array_equal(benchmark(run, **inputs), expected)
  # test jit output actually changes with different inputs
  with np.testing.assert_raises(AssertionError): np.testing.assert_array_equal(benchmark(run, **make_inputs(43)), expected)
  # benchmarks
  for i in range(args.benchmark_runs):
    np.testing.assert_array_equal(benchmark(run, cb=lambda t: print(f"  [{i}/{args.benchmark_runs}] {t*1e3:.2f} ms"), **inputs), expected)

  if args.retargetable: make_retargetable(run)

  artifact = {'metadata': {}, 'run': run, 'input_specs': specs}
  with open(args.output, 'wb') as f: pickle.dump(artifact, f)

  # test pickled jit
  with open(args.output, 'rb') as f: loaded = pickle.load(f)
  if args.retargetable: loaded['run'].captured._linear = lower_and_compile(loaded['run'].captured._linear)
  np.testing.assert_array_equal(benchmark(loaded['run'], **make_inputs(42)), expected)
