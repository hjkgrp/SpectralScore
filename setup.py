from setuptools import setup, find_packages

setup(
    name="SpectralScore",
    author="Jacob Toney",
    author_email="jwt@mit.edu",
    description="Molecular fingerprints from spectral graph theory",
    long_description="3D-aware physics-based spectral similarity metrics at linear algebra speed",
    packages=find_packages(),
    install_requires=[
        "pip",
        "igraph",
        "joblib",
        "jupyterlab",
        "leidenalg",
        "matplotlib",
        "networkx",
        "numba",
        "numpy",
        "pandas",
        "psutil",
        "py3Dmol",
        "rdkit",
        "seaborn",
        "scikit-learn",
        "scipy",
        "tqdm",
    ],
    extras_require={
        "cpu": [
            "faiss-cpu",
        ],
        "gpu": [
            "cupy-cuda12x",
            "faiss-gpu-cu12",
        ],
    },

)
