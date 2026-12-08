from glob import glob

from setuptools import find_packages, setup

package_name = "semantic_mapping_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Equipo Robótica Inteligente",
    maintainer_email="user@example.com",
    description="Mapa semántico 3D sobre Oxford Spires",
    license="MIT",
    entry_points={
        "console_scripts": [
            "dataset_player = semantic_mapping_ros.dataset_player:main",
            "segmentation_node = semantic_mapping_ros.segmentation_node:main",
            "semantic_mapper_node = semantic_mapping_ros.semantic_mapper_node:main",
        ],
    },
)
