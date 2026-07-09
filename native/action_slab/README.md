# Prefix-LM Slab Backend

This directory keeps the historical path name `action_slab/`, but the current backend is more
precisely a prefix-LM slab backend.

`g346_full_slab_backend.cpp` is the accepted no-profile HIP/hipBLAS backend for
`paligemma.model.language_model.layers[0:4]`. It is not the complete Gemma denoise action expert.

The deploy runtime loads the built library from:

`build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so`
