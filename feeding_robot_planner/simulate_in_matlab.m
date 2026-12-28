function simulate_in_matlab()
    %% MATLAB as a MoveIt! 2 Client for myCobot 280
    %==========================================================================
    % 描述:
    %   本脚本将MATLAB作为MoveIt!的高级客户端，用于指挥ROS中的MoveIt!服务
    %   进行专业的、带碰撞检测的运动规划。
    % 
    %   工作流程:
    %   1. 在终端中启动MoveIt!服务: 
    %      `ros2 launch mycobot_280_moveit2 demo.launch.py`
    %   2. 等待RViz加载完毕，并在终端看到 "You can start planning now!"
    %   3. 在MATLAB中运行此脚本。
    %   4. 脚本会连接到MoveIt!，在场景中添加障碍物，然后发送一系列运动目标。
    %   5. 在RViz中观察机器人的无碰撞运动。
    %==========================================================================
    
    clc;
    % clear; % Commenting out clear as it can interfere with ROS object handles
    close all;

    %% --- 步骤 1: 初始化ROS节点并连接到MoveIt! ---
    fprintf('1. 正在初始化ROS 2节点并连接到MoveIt!……\n');
    try
        ros2node = ros2node('/matlab_moveit_client');
    catch ME
        error('无法初始化ROS 2节点: %s', ME.message);
    end
    
    % 创建一个MoveIt!的 "MoveGroup" 客户端
    % planning_group的名称需要与您MoveIt!配置中的组名完全一致
    % 通常是 'mycobot_280' 或 'arm_group'
    planning_group = 'mycobot_280'; 
    move_group_client = moveit_client(ros2node, planning_group);
    fprintf('   成功连接到MoveIt!服务，规划组: %s \n', planning_group);
    
    % 获取规划场景，用于添加障碍物
    planning_scene = move_group_client.get_planning_scene();

    %% --- 步骤 2: 在MoveIt!场景中定义并添加障碍物 ---
    fprintf('2. 正在向MoveIt!场景中添加障碍物……\n');
    
    % 定义碗的位置和STL路径
    bowl_stl_path = '/home/ps/下载/Popcorn_bowl_v1.stl';
    bowl_position = [0.25, 0, 0.1];
    bowl_pose = trvec2tform(bowl_position - [0, 0, 0.05]);
    
    % 将碗添加为碰撞对象 (ID, 位姿, STL路径, 缩放)
    planning_scene.add_mesh('bowl', bowl_pose, bowl_stl_path, [0.001, 0.001, 0.001]);
    fprintf('   已添加 "bowl" 到规划场景。\n');
    
    % 添加桌子作为碰撞对象 (ID, 尺寸[x,y,z], 位姿)
    table_pose = trvec2tform([0.15, 0, -0.02]); % 桌子在机器人基座下方
    planning_scene.add_box('table', [0.6, 0.8, 0.04], table_pose);
    fprintf('   已添加 "table" 到规划场景。\n');

    % 更新规划场景以应用更改
    planning_scene.update();
    pause(1); % 等待场景更新

    %% --- 步骤 3: 定义目标位姿 ---
    fprintf('3. 定义一系列目标位姿……\n');
    ee_name = 'joint6_flange'; % 通常我们规划到法兰盘
    
    scoop_orientation = eul2tform([0, 5*pi/6, 0]);
    feed_orientation  = eul2tform([0, pi/2, 0]);
    
    pose_above_bowl = trvec2tform(bowl_position + [0, 0, 0.12]) * scoop_orientation;
    pose_in_bowl = trvec2tform(bowl_position) * scoop_orientation;
    pose_transition = trvec2tform([0.2, 0, 0.35]) * feed_orientation;
    pose_at_mouth = trvec2tform([0.28, 0, 0.3]) * feed_orientation;

    %% --- 步骤 4: 依次规划并执行运动 ---
    fprintf('4. 开始依次规划并执行运动……\n');
    fprintf('   请在RViz中观察运动过程。\n');

    % 移动到碗的上方
    fprintf('   目标: 移动到碗的上方……\n');
    move_group_client.set_pose_target(pose_above_bowl, ee_name);
    [success, plan] = move_group_client.plan();
    if success
        fprintf('      规划成功，正在执行……\n');
        move_group_client.execute(plan);
    else
        error('      移动到碗上方失败：无法规划路径！');
    end
    
    % 移动到碗里 (舀取)
    fprintf('   目标: 移动到碗里……\n');
    move_group_client.set_pose_target(pose_in_bowl, ee_name);
    [success, plan] = move_group_client.plan();
    if success
        fprintf('      规划成功，正在执行……\n');
        move_group_client.execute(plan);
    else
        warning('      移动到碗里失败：无法规划路径！');
    end

    % 移动到过渡点
    fprintf('   目标: 移动到过渡点……\n');
    move_group_client.set_pose_target(pose_transition, ee_name);
    [success, plan] = move_group_client.plan();
    if success
        fprintf('      规划成功，正在执行……\n');
        move_group_client.execute(plan);
    else
        error('      移动到过渡点失败：无法规划路径！');
    end

    % 移动到嘴边
    fprintf('   目标: 移动到嘴边……\n');
    move_group_client.set_pose_target(pose_at_mouth, ee_name);
    [success, plan] = move_group_client.plan();
    if success
        fprintf('      规划成功，正在执行……\n');
        move_group_client.execute(plan);
    else
        error('      移动到嘴边失败：无法规划路径！');
    end

    % 回到初始位置
    fprintf('   目标: 回到初始位置……\n');
    move_group_client.set_named_target('home');
    [success, plan] = move_group_client.plan();
    if success
        fprintf('      规划成功，正在执行……\n');
        move_group_client.execute(plan);
    else
        warning('      回到初始位置失败：无法规划路径！');
    end

    fprintf('5. 所有规划和执行任务完成！\n');

end
