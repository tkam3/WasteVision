"""Optional hidden CUDA capability probe; no downloads or model loading."""
import argparse
import json
import os


def probe():
    if os.environ.get('WV_FORCE_CPU') == '1':
        return {'available': False, 'reason': 'CPU mode selected'}
    try:
        import torch
        if torch.version.cuda is None or not torch.cuda.is_available():
            return {'available': False, 'reason': 'No compatible NVIDIA GPU and driver found'}
        # Exercise the installed wheel's native kernels, including NMS. Merely
        # allocating memory does not detect an unsupported GPU architecture.
        import torchvision
        boxes = torch.tensor([[0., 0., 2., 2.]], device='cuda:0')
        scores = torch.ones(1, device='cuda:0')
        result = torchvision.ops.nms(boxes, scores, .7)
        if result.cpu().tolist() != [0]:
            raise RuntimeError('The GPU native operation did not reproduce its result.')
        info = {'available': True, 'device': 'cuda:0',
                'name': str(torch.cuda.get_device_name(0)), 'torch': torch.__version__,
                'cuda': torch.version.cuda, 'reason': 'Compatible NVIDIA GPU and bundled runtime'}
        del boxes, scores, result
        torch.cuda.empty_cache()
        return info
    except Exception as error:
        return {'available': False, 'reason': 'GPU check failed (' + type(error).__name__ + ')'}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(probe(), ensure_ascii=True), flush=True)
