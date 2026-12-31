"""Select a local device without probing CUDA on the explicit CPU path."""
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def device_info():
    preference = os.environ.get('WV_DEVICE', 'cpu').lower()
    if os.environ.get('WV_FORCE_CPU') == '1' or preference == 'cpu':
        return {'device': 'CPU', 'device_id': 'cpu', 'device_name': None,
                'reason': os.environ.get('WV_RUNTIME_REASON', 'Dedicated CPU runtime')}
    if preference not in ('cuda:0', '0', 'gpu', 'auto'):
        raise ValueError('Unsupported local compute device preference.')
    try:
        import torch
        if torch.version.cuda is not None and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            return {'device': 'GPU', 'device_id': 'cuda:0',
                    'device_name': str(torch.cuda.get_device_name(0)),
                    'reason': 'Compatible local NVIDIA GPU'}
        reason = 'No compatible NVIDIA GPU is available; using CPU'
    except (ImportError, OSError, RuntimeError) as error:
        reason = 'GPU runtime unavailable; using CPU (' + type(error).__name__ + ')'
    return {'device': 'CPU', 'device_id': 'cpu', 'device_name': None, 'reason': reason}


def execution_device():
    return device_info()['device_id']
