"""Install with:  pip install -e .   (then `import empathy_circuits`)."""
from pathlib import Path
from setuptools import find_packages, setup

setup(
    name="empathy_circuits",
    version="0.1.0",
    description="Mechanistic analysis of empathy circuits in LLMs and VLMs (subspace, causal mediation, universality)",
    long_description=(Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "torch>=2.1.0", "transformers>=4.46.0", "accelerate>=0.30.0", "numpy", "scipy",
        "scikit-learn", "pandas", "datasets", "bert-score", "Pillow", "PyYAML", "tqdm", "matplotlib",
    ],
    extras_require={"quant": ["bitsandbytes>=0.43.0"], "dev": ["pytest>=8.0.0"]},
)
