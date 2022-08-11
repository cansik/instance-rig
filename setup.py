from pathlib import Path

from setuptools import setup, find_packages

NAME = 'project-rig'

required_packages = find_packages(exclude=["test", "apps"])

with open('requirements.txt') as f:
    required = f.read().splitlines()

# read readme
current_dir = Path(__file__).parent
long_description = (current_dir / "README.md").read_text()

setup(
    name=NAME,
    version='0.1.0',
    packages=required_packages,
    url='https://github.com/cansik/project-rig',
    license='MIT License',
    author='Florian Bruggisser',
    author_email='github@broox.ch',
    description='3D Human pose auto rigging by using 2d projections and pose detection.',
    install_requires=required,
    long_description=long_description,
    long_description_content_type="text/markdown",
    entry_points={
        'console_scripts': [
            'project-rig = projectrig.__main__:main',
        ],
    },
)
