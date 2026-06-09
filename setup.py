from setuptools import setup, find_packages

setup(
    name="upscale_image_SK",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "opencv-python",
        "numpy",
        "torch",
        "basicsr",
        "realesrgan",
        "glob2",
        "tqdm",
    ],
)