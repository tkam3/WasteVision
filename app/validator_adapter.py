"""Metadata contracts plus lazy native validator class factory; no AP rewrite."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tile_geometry import WHOLE, TILED, require

VARIANT_SCHEMA = 'wastevision-v6-inference-variant-v1'
PROTOCOL_EXTRA = {'conf': .001, 'iou': .7, 'max_det': 300, 'multi_label': True,
    'tile_microbatch': 4, 'allow_tf32': False, 'cudnn_allow_tf32': False,
    'whole_preprocessing': 'pinned_native_batch_context', 'rect': True, 'pad': .5}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha(path)}


def check_ref(row):
    path = Path(row['path']).resolve(strict=True)
    require(path.is_file() and sha(path) == row['sha256'], 'Frozen inference software/geometry changed: ' + str(path))
    return path


def method_geometry(method_id):
    plan = json.loads((HERE / 'METHOD_PLAN.json').read_text(encoding='utf-8'))
    require(method_id in (WHOLE, TILED), 'Unknown inference variant; do not invent a tile configuration.')
    return next(row for row in plan['methods'] if row['id'] == method_id)


def make_variant(method_id, protocol):
    core = {**protocol, **PROTOCOL_EXTRA}
    require(core.get('imgsz') == 960 and core.get('half') is False and core.get('workers') == 0
        and core.get('device') in ('cpu', '0') and core.get('batch') in (4, 8), 'Use the frozen CPU/GPU FP32 profile.')
    return {'schema': VARIANT_SCHEMA, 'id': method_id, 'method_plan': ref(HERE / 'METHOD_PLAN.json'),
        'core': ref(HERE / 'inference_core.py'), 'geometry_helper': ref(HERE / 'tile_geometry.py'),
        'validator_adapter': ref(__file__), 'geometry': deepcopy(method_geometry(method_id)), 'protocol': core}


def verify_geometry_sources(variant):
    require(variant.get('schema') == VARIANT_SCHEMA and variant.get('id') in (WHOLE, TILED),
            'Missing explicit inference variant identity.')
    expected = {'method_plan': HERE / 'METHOD_PLAN.json', 'core': HERE / 'inference_core.py',
                'geometry_helper': HERE / 'tile_geometry.py', 'validator_adapter': Path(__file__)}
    for key, path in expected.items():
        require(check_ref(variant[key]) == path.resolve(), 'Inference helper location changed.')
    require(variant['geometry'] == method_geometry(variant['id']), 'Frozen method geometry differs.')
    return variant


def verify_variant(variant):
    verify_geometry_sources(variant)
    protocol = variant['protocol']
    require(all(protocol.get(k) == v for k, v in PROTOCOL_EXTRA.items())
        and protocol.get('imgsz') == 960 and protocol.get('half') is False and protocol.get('workers') == 0
        and protocol.get('device') in ('cpu', '0') and protocol.get('batch') in (4, 8), 'Inference runtime profile differs.')
    return variant


def for_runtime_protocol(inference_variant, protocol):
    """Permitted final CPU/GPU override; method/source hashes never change."""
    verify_variant(inference_variant)
    require(all(protocol.get(k) == v for k, v in {'imgsz': 960, 'workers': 0, 'half': False,
        'conf': .001, 'iou': .7, 'max_det': 300}.items()), 'Final benchmark must retain the frozen numeric protocol.')
    require(protocol['device'] in ('cpu', '0') and protocol['batch'] in (4, 8), 'Unsupported final runtime profile.')
    output = deepcopy(inference_variant)
    output['protocol'].update(protocol)
    verify_variant(output)
    return output


def verify_portable_sources(inference_variant, app_root):
    """Verify app-local files/geometry without inventing benchmark UI parameters."""
    app_root = Path(app_root).resolve(strict=True)
    require(app_root == HERE, 'Load the portable app-local adapter, not a WORK adapter for another root.')
    require(inference_variant.get('schema') == VARIANT_SCHEMA and inference_variant.get('id') in (WHOLE, TILED),
            'A V6 variant is required; legacy whole fallback belongs to the caller.')
    mapping = inference_variant.get('portable_inference_code', {})
    names = {'inference_core.py', 'tile_geometry.py', 'validator_adapter.py', 'METHOD_PLAN.json'}
    require(set(mapping) == names, 'Portable inference dependency map is incomplete.')
    for name in names:
        require(isinstance(mapping[name], str) and sha(app_root / name) == mapping[name], 'Portable inference file hash differs: ' + name)
    keys = {'method_plan': 'METHOD_PLAN.json', 'core': 'inference_core.py',
            'geometry_helper': 'tile_geometry.py', 'validator_adapter': 'validator_adapter.py'}
    output = deepcopy(inference_variant)
    output['historical_source_refs'] = {key: deepcopy(inference_variant[key]) for key in keys}
    for key, name in keys.items():
        require(inference_variant[key]['sha256'] == mapping[name], 'Bundled and frozen source bytes differ.')
        output[key] = ref(app_root / name)
    output['portable_runtime_rebinding'] = True
    verify_geometry_sources(output)
    return output


def portable_variant(inference_variant, app_root, runtime_protocol):
    """Verified local rebinding plus the strict numeric benchmark protocol."""
    return for_runtime_protocol(verify_portable_sources(inference_variant, app_root), runtime_protocol)


def make_validator_class(inference_variant):
    """Only input/inference/postprocessing change; metric methods are native."""
    verify_variant(inference_variant)
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.patches import imread
    from inference_core import configure_fp32, native_whole_metadata, enhance_precomputed_batch
    configure_fp32()
    method_id = inference_variant['id']
    frozen = deepcopy(inference_variant)

    class NativeMethodValidator(DetectionValidator):
        def init_metrics(self, model):
            configure_fp32()
            require(not self.training and not self.args.half and self.args.conf == .001
                and self.args.iou == .7 and self.args.max_det == 300 and self.args.rect
                and not self.args.single_cls and not self.args.agnostic_nms,
                'Method benchmarking must use native FP32 rect validation and fixed AP/NMS parameters.')
            self._method_backend = model
            self.method_diagnostics = []
            self.inference_variant = frozen
            return super().init_metrics(model)

        def preprocess(self, batch):
            result = super().preprocess(batch)
            self._method_batch = result
            return result

        def postprocess(self, preds):
            if method_id == WHOLE:
                return super().postprocess(preds)
            batch = self._method_batch
            frames = [imread(path) for path in batch['im_file']]
            output = enhance_precomputed_batch(self._method_backend, preds, frames,
                native_whole_metadata(batch), method_id, frozen['protocol']['tile_microbatch'], .001, .7)
            self.method_diagnostics.extend(output['diagnostics'])
            return output['native_predictions']

    return NativeMethodValidator
