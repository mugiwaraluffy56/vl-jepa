from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="vl-jepa",
    version="0.1.0",
    description="Vision-Language Joint Embedding Predictive Architecture (VL-JEPA)",
    author="VL-JEPA Authors",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "vljepa-train=scripts.train:main",
            "vljepa-eval=scripts.evaluate:main",
        ]
    },
)
