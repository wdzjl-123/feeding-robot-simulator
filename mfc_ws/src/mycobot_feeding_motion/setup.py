from setuptools import find_packages, setup

package_name = 'mycobot_feeding_motion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ps',
    maintainer_email='ps@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'motion_node = mycobot_feeding_motion.motion_node:main',
            'motion_node_ik = mycobot_feeding_motion.motion_node_ik:main',
        ],
    },
)
