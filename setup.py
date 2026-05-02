from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [l.strip() for l in f if l.strip() and not l.startswith("#")]

setup(
    name="vl-jepa",
    version="0.1.0",
    description="Vision-Language Joint Embedding Predictive Architecture (VL-JEPA)",
    python_requires=">=3.9",
    install_requires=requirements,
    py_modules=[
        "vision_encoder",
        "language_encoder",
        "predictor",
        "vl_jepa",
        "masking",
        "dataset",
        "losses",
        "trainer",
        "vector_db",
        "utils",
    ],
    entry_points={
        "console_scripts": [
            "vljepa-train=train:main",
            "vljepa-eval=evaluate:main",
        ]
    },
)
