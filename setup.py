# setup.py

from setuptools import setup, find_packages

setup(
    name="ambedkargpt",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "PyYAML",
        "sentence-transformers",
        "spacy",
        "networkx",
        "faiss-cpu",
        "langchain",
        "ollama",
        "pdfplumber",
        "leidenalg",
        "igraph",
    ],
    python_requires=">=3.10",
)
