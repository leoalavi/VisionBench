"""VisionBench: a small, licence-aware benchmark of modern vision backbones.

The package sits beside the original CIFAR-10 modules (``model_utils``,
``benchmark_data``, ``predict``, ``gradcam``) and never modifies them.
Public entry points:

    visionbench.registry.get_spec / list_specs   model metadata and licences
    visionbench.inference.VisionService          classification and embeddings
    python -m visionbench --help                 experiments and measurement
"""

SCHEMA_VERSION = "1.0"
