cmake_minimum_required(VERSION 3.22)
project(mycobot_280_moveit2)

find_package(ament_cmake REQUIRED)

# 只在目录存在时安装（避免 srdf/urdf 不存在时报错）
foreach(dir launch config)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
    install(DIRECTORY ${dir}/
      DESTINATION share/${PROJECT_NAME}/${dir})
  endif()
endforeach()

# 可选安装（没有这个文件也不报错）
install(FILES .setup_assistant
  DESTINATION share/${PROJECT_NAME}
  OPTIONAL)

# 关键：让 ament 能索引到这个包
# 确保源码里存在 resource/mycobot_280_moveit2 且内容只有一行：mycobot_280_moveit2
install(FILES resource/mycobot_280_moveit2
  DESTINATION share/ament_index/resource_index/packages)

ament_package()
