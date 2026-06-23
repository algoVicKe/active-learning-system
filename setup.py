from setuptools import setup, find_packages

setup(
    name="active-learning-system",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
    ],
    python_requires=">=3.8",
)
