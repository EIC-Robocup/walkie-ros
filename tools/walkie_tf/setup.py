import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'walkie_tf'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='walkie',
    maintainer_email='sutigran2557@gmail.com',
    description='TF transform lookup service node and IMU joint correction for Walkie robots',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'tf_server = walkie_tf.tf_server_node:main',
            'head_imu_corrector = walkie_tf.head_imu_corrector_node:main',
        ],
    },
)
