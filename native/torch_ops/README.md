# Torch Op Dispatchers

`action_slab_dispatcher.cpp` registers `torch.ops.so101_pi05_g384.four_layer_slab` and forwards
CUDA/HIP tensors into the G346 prefix-LM slab runner. The source file name is a legacy path name,
not a claim that the full Gemma denoise action expert is covered by this native op.

The G384/G385 builder rewrites this source from the configured runner library and weight manifest before compiling the extension.
