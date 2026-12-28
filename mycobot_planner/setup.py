from setuptools import find_packages, setup

package_name = 'mycobot_planner'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/rrt_planner.launch.py', 'launch/planning_node.launch.py']),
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
            'rrt_planner_node = mycobot_planner.scripts.rrt_planner_node:main',
            'planning_node = mycobot_planner.planning_node:main',
        ],
    },
)
