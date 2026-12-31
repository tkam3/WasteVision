"""Scoped classification loss for datasets with incomplete class coverage.

Pinned integration: Ultralytics8.3.221 three-class detection. WaRP-D labels
bottles/cans but leaves ordinary paper unlabelled. Its missing paper labels must
not teach the classifier that visible paper is background. Box/DFL and known
class assignment remain exactly the vendor implementation.

Install after trainer EMA creation via on_pretrain_routine_end. The live training
model keeps its native class; the saved EMA checkpoint carries no custom loss.
Disable cross-image mixing whenever image cohorts have different class scopes.
"""
from pathlib import Path


def normalize_rules(rules):
    result = []
    for row in rules:
        prefix = str(row['image_prefix'])
        classes = tuple(sorted(set(int(value) for value in row['known_class_ids'])))
        if not prefix or not classes or not set(classes) <= {0, 1, 2}:
            raise ValueError('Invalid partial-label image prefix or known classes.')
        result.append({'image_prefix': prefix, 'known_class_ids': classes})
    return result


def known_classes_for_image(path, rules):
    name = Path(path).name
    matching = [row['known_class_ids'] for row in rules if name.startswith(row['image_prefix'])]
    if len(matching) > 1:
        raise ValueError('Ambiguous partial-label rules for ' + name)
    return matching[0] if matching else (0, 1, 2)


def make_partial_detection_loss(model, rules):
    """Create a standard v8 criterion with only the unknown BCE terms masked."""
    import torch
    import ultralytics
    from ultralytics.utils.loss import v8DetectionLoss
    if ultralytics.__version__ != '8.3.221':
        raise RuntimeError('Partial-label integration requires the pinned Ultralytics8.3.221 runtime.')
    rules = normalize_rules(rules)
    if model.model[-1].nc != 3:
        raise ValueError('Partial labels are defined for the three canonical classes.')

    class ScopedBCE(torch.nn.BCEWithLogitsLoss):
        def __init__(self):
            super().__init__(reduction='none')
            self.class_mask = None

        def forward(self, logits, targets):
            losses = super().forward(logits, targets)
            if losses.ndim != 3 or self.class_mask is None or tuple(self.class_mask.shape) != (losses.shape[0], 1, 3):
                raise RuntimeError('Unexpected vendor BCE shape or missing per-image class scope.')
            return losses * self.class_mask.to(device=losses.device, dtype=losses.dtype)

    class ScopedDetectionLoss(v8DetectionLoss):
        def __init__(self):
            super().__init__(model)
            self.bce = ScopedBCE()
            self.rules = rules
            self.scoped_batches = 0
            self.scoped_images = 0

        def __call__(self, preds, batch):
            paths = batch.get('im_file')
            if not paths or len(paths) != len(batch['img']):
                raise RuntimeError('Partial-label training requires the source path for every batch row.')
            mask = torch.ones(len(paths), 1, 3, device=self.device)
            scoped = 0
            for index, path in enumerate(paths):
                known = known_classes_for_image(path, self.rules)
                unknown = set(range(3)) - set(known)
                if unknown:
                    scoped += 1
                    mask[index, 0, list(unknown)] = 0
                    selected = batch['cls'][batch['batch_idx'].view(-1).long() == index].view(-1)
                    if any(int(value) not in known for value in selected.tolist()):
                        raise RuntimeError('A source contains ground truth outside its declared class coverage.')
            self.bce.class_mask = mask
            self.scoped_batches += 1
            self.scoped_images += scoped
            return super().__call__(preds, batch)

    return ScopedDetectionLoss()


def install_partial_label_loss(trainer, rules):
    """Attach only to the training model after the native EMA was constructed."""
    if trainer.ema is None:
        raise RuntimeError('Install partial-label loss after EMA initialization.')
    for key in ('mosaic', 'mixup', 'copy_paste', 'cutmix'):
        if getattr(trainer.args, key, 0):
            raise RuntimeError('Partial-label sources require ' + key + '=0; mixed-source coverage is otherwise ambiguous.')
    criterion = make_partial_detection_loss(trainer.model, rules)
    trainer.model.criterion = criterion
    # Vendor EMA copies state_dict tensors, not arbitrary criterion attributes.
    # Explicitly reject custom criterion leakage into serializable EMA weights.
    # Loaded source checkpoints can already contain a vendor criterion cached
    # by earlier validation. It is runtime state, so discard it as well.
    if hasattr(trainer.ema.ema, 'criterion'):
        delattr(trainer.ema.ema, 'criterion')
    return {'rules': normalize_rules(rules), 'training_model_class': type(trainer.model).__name__,
        'ema_has_custom_criterion': False, 'cross_image_mixing_disabled': True}
