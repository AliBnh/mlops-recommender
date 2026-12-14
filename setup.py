from setuptools import find_packages, setup

setup(
    name="mlops-recommender",
    version="0.1.0",
    description="MovieLens MLOps recommendation system",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
)
