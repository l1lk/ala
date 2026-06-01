"""ALA (Active Learning Attack) reusable library.

Consolidated from the original alattack_aaai repository's scattered modules:

* ``core_adv_v2`` / ``core_adv_v2_mnist`` / ``core_adv_v2_svhn``
  → :mod:`alalib.core` (merged; dataset selected at runtime via
  ``_resolve_bd_module(ds_name)`` in :mod:`alalib.core.environment`).
* ``core``       → :mod:`alalib.core_base` (renamed; depended on for
  ``BaseDataset``, ``EarlyStopping`` etc.).
* ``core_overlap`` → :mod:`alalib.core_overlap` (kept separate;
  semantically different ``_fit_classifier`` used by Group A poison-opt).
* plus :mod:`alalib.classifiers`, :mod:`alalib.datasets`, :mod:`alalib.agents`,
  :mod:`alalib.configs`, :mod:`alalib.backdoor_attack`,
  :mod:`alalib.transferattack`, :mod:`alalib.mutators`,
  :mod:`alalib.experiment_util`.

All external paths (datasets, checkpoints, logs, outputs) are resolved through
:mod:`paths` at the workspace root. Override via ``ALATTACK_ROOT`` env var.
"""
