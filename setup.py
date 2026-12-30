from setuptools import setup, find_packages

setup(
    name="deeptuner",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "PyYAML>=6.0",
        "future",
    ],
    extras_require={
        "training": [
            "torch>=1.9.0",
            "numpy",
            "pandas",
            "MinkowskiEngine>=0.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "deeptuner=deeptuner.cli:main",
        ]
    },
)
