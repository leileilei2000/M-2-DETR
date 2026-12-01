# Modified for the DEIM-RGBT release; see docs/CHANGES.md.
"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

def stats(cfg, input_shape=None):
    """Report parameter count without mutating or deploying the training model."""
    params = sum(parameter.numel() for parameter in cfg.model.parameters())
    return params, {'Parameters': params}
