%% myCobot 280 Pi 仿真脚本 (最终版 - 动态"凝视"舀取)
%==========================================================================
% 描述:
%   本脚本为最终技术集成版本。引入了"凝视约束"(Look-At Constraint)
%   的动态姿态生成策略。在舀取过程中，机器人末端会持续、灵活地
%   旋转，使其主轴始终指向碗底中心，从而实现最自然、最智能的
%   "自上而下"的倾斜舀取动作。
%==========================================================================
clear;
clc;
close all;

%% --- 步骤 0: 用户配置区域 ---
urdf_path = '/home/ps/PycharmProjects/mycobot_ros2/mycobot_description/urdf/mycobot_280_pi/mycobot_280_pi_matlab.urdf';
spoon_stl_path = '/home/ps/下载/Spoon.STL';
bowl_stl_path = '/home/ps/下载/Popcorn_bowl_v1.stl';
face_stl_path = '/home/ps/下载/ImageToStl.com_uploads_files/2841643_Human+Head+Scan/Human Head Scan.stl';
model_scale_factor = 0.001;

%% --- 步骤 1: 加载机器人与安装勺子 ---
fprintf('1. 正在加载机器人模型并安装勺子...\n');
try; robot = importrobot(urdf_path, 'DataFormat', 'column'); robot.Gravity = [0, 0, -9.81]; catch ME; error('机器人URDF模型导入失败。错误: %s', ME.message); end
robot_ee_name = 'joint6_flange';
try; [faces, vertices, ~] = stlread_community(spoon_stl_path); scaled_vertices = vertices * model_scale_factor; temp_spoon_stl_path = fullfile(tempdir, 'temp_spoon_visual.stl'); my_stlwrite(temp_spoon_stl_path, struct('faces', faces, 'vertices', scaled_vertices)); catch ME; error('读取或处理勺子STL文件失败。错误: %s', ME.message); end
spoon = rigidBody('spoon'); j_spoon = rigidBodyJoint('j_spoon','fixed');
outward_offset = 0.05; fprintf('   勺子将向前额外伸出 %.2f 厘米。\n', outward_offset*100);
spoon_center = mean(scaled_vertices, 1);
spoon_rotation_matrix = eul2tform([0, pi/2, 0], 'ZYX'); 
R = spoon_rotation_matrix(1:3, 1:3); t_center = -R * spoon_center';
T_center_rotate = [R, t_center; 0 0 0 1];
T_offset = trvec2tform([0, 0, outward_offset]);
T_spoon = T_offset * T_center_rotate;
setFixedTransform(j_spoon, T_spoon); spoon.Joint = j_spoon;
addVisual(spoon, 'Mesh', temp_spoon_stl_path); addBody(robot, spoon, robot_ee_name);
bowl_tip_offset = min(scaled_vertices(:,1));
bowl_tip = rigidBody('bowl_tip');
j_bowltip = rigidBodyJoint('j_bowltip', 'fixed');
T_bowltip = trvec2tform([bowl_tip_offset, 0, 0]);
setFixedTransform(j_bowltip, T_bowltip); bowl_tip.Joint = j_bowltip;
addBody(robot, bowl_tip, 'spoon');
fprintf('   勺子安装成功 (Z轴负向模式 & TCP @ 勺头尖端)。\n');

%% --- 步骤 2: 设计场景与关键位姿 ---
fprintf('2. 正在设计场景与关键位姿...\n');
figure('Name', 'myCobot 280 Pi - 动态"凝视"舀取', 'Units', 'normalized', 'OuterPosition', [0.1 0.1, 0.8, 0.8]);
axesHandle = gca; eeName = 'bowl_tip'; homeConfig = homeConfiguration(robot);
show(robot, homeConfig, 'Visuals', 'on', 'Parent', axesHandle, 'Frames', 'off'); 
title('场景初始化');
% --- 修改点 1: 拉大仿真空间 ---
axis([-0.5 0.7 -0.6 0.6 -0.3 0.7]); 
axis equal; grid on; view(80, 45); rotate3d on;
camlight headlight; material dull;
drawnow;

% 场景布局
bowl_position = [0.2, 0, 0.1];
mouth_position = [0.18, 0, 0.28];
lift_height = 0.12; 

% 定义姿态
scoop_approach_orientation = eul2tform([0, pi/3, 0]); % 60度接近姿态
transport_orientation = eul2tform([0, pi/2, 0]);
fprintf('   将采用动态"凝视"舀取策略。\n');

% 定义路径点
pose_A = getTransform(robot, homeConfig, eeName);
% B点: 碗正上方的准备点
pose_B_ready = trvec2tform(bowl_position + [0,0,lift_height]) * scoop_approach_orientation;
% C点: 碗底的舀取点 (姿态将由动态规划生成，此处仅为位置目标)
pose_C_scoop = trvec2tform(bowl_position) * scoop_approach_orientation;
% D点: 抬起点
pose_D_lift = trvec2tform(bowl_position + [0,0,lift_height]) * transport_orientation;
% E点: 送至嘴边
pose_E_delivery = trvec2tform(mouth_position) * transport_orientation;

%% --- 步骤 3: 渲染环境模型 ---
fprintf('3. 正在渲染环境模型...\n');
hold(axesHandle, 'on');
bowl_pose = trvec2tform(bowl_position - [0, 0, 0.05]);
plot_stl(bowl_stl_path, axesHandle, bowl_pose, [0.8 0.7, 0.6], model_scale_factor);
plot3(axesHandle, mouth_position(1), mouth_position(2), mouth_position(3), 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 6);
drawnow;

%% --- 步骤 4: 混合路径规划 ---
fprintf('4. 正在生成理想路径...\n');
% --- 修改点 2: 引入新的路径段类型 'scoop_look_at' ---
waypointPoses = {pose_A, pose_B_ready, pose_C_scoop, pose_D_lift, pose_E_delivery, pose_B_ready};
segmentTypes = {'line', 'scoop_look_at', 'line', 'line', 'line'};
segmentDurations = [2.5, 2.0, 1.5, 2.0, 2.5]; 
fps = 30;
T_ideal = [];
for i = 1:numel(waypointPoses)-1
    T0 = waypointPoses{i}; T1 = waypointPoses{i+1};
    numSteps = round(segmentDurations(i) * fps);
    if numSteps == 0; continue; end
    fprintf('   正在规划第 %d 段 (%s)... \n', i, segmentTypes{i});
    
    T_segment = zeros(4,4,numSteps);
    switch segmentTypes{i}
        case 'line'
            T_segment = ctraj(T0, T1, numSteps);
        case 'scoop_look_at'
            % --- 核心：动态姿态生成 ---
            p_start = T0(1:3, 4);
            p_end = T1(1:3, 4);
            target_point = bowl_position'; % 凝视的目标点
            
            for k = 1:numSteps
                % 1. 计算当前步的位置
                s = (k-1)/(numSteps-1);
                p_current = p_start*(1-s) + p_end*s;
                
                % 2. 计算"凝视"姿态
                z_axis = target_point - p_current;
                z_axis = z_axis / norm(z_axis);
                
                % 构造旋转矩阵，确保Z轴指向目标
                % x_axis = cross([0;1;0], z_axis); % 用Y轴做参考避免万向节锁
                x_axis = cross([sin(s*pi);cos(s*pi);1], z_axis); % 动态变化的参考轴，更稳定
                if norm(x_axis) < 1e-6; x_axis = [1;0;0]; end % 容错
                x_axis = x_axis / norm(x_axis);
                y_axis = cross(z_axis, x_axis);
                
                R_look_at = [x_axis, y_axis, z_axis];
                
                % 3. 组合成变换矩阵
                T_segment(:,:,k) = [R_look_at, p_current; 0 0 0 1];
            end
    end
    
    if i < numel(waypointPoses)-1; T_ideal = cat(3, T_ideal, T_segment(:,:,1:end-1));
    else; T_ideal = cat(3, T_ideal, T_segment); end
end
% ... (后续代码与之前版本完全相同，为了简洁此处省略) ...
sampling_step = 10;
guide_indices = unique([1, sampling_step:sampling_step:size(T_ideal,3), size(T_ideal,3)]);
q_guides = zeros(numel(homeConfig), numel(guide_indices));
currentConfig = homeConfig;
gik = generalizedInverseKinematics('RigidBodyTree', robot, 'ConstraintInputs', {'pose', 'joint'});
jointBounds = constraintJointBounds(robot);
poseConstraint = constraintPoseTarget(eeName);
poseConstraint.OrientationTolerance = deg2rad(90); 
poseConstraint.PositionTolerance = 0.005;
fprintf('   正在求解路径引导点...\n');
for i = 1:numel(guide_indices)
    idx = guide_indices(i);
    poseConstraint.TargetTransform = T_ideal(:,:,idx);
    [config, solInfo] = gik(currentConfig, poseConstraint, jointBounds);
    if solInfo.ExitFlag > 0; q_guides(:,i) = config; currentConfig = config;
    else; error('路径引导点 %d (在理想轨迹的第 %d 步) 求解失败。', i, idx); end
end
fprintf('   正在生成最终的、最平滑的关节空间轨迹...\n');
totalDuration = sum(segmentDurations);
guide_times = linspace(0, totalDuration, size(q_guides, 2));
num_samples = round(totalDuration * fps);
[q_trajectory, ~, ~] = minjerkpolytraj(q_guides, guide_times, num_samples);
fprintf('4.5. 正在计算并预先绘制红色轨迹路径...\n');
num_points = size(q_trajectory, 2);
path_points = zeros(3, num_points);
for i = 1:num_points
    T_point = getTransform(robot, q_trajectory(:,i), eeName);
    path_points(:,i) = T_point(1:3, 4);
end
plot3(axesHandle, path_points(1,:), path_points(2,:), path_points(3,:), 'r', 'LineWidth', 1.5);
drawnow;
fprintf('   轨迹生成完毕，开始执行动画...\n');
timePoints = linspace(0, totalDuration, num_points);
for k = 1:size(q_trajectory, 2)
    if ~ishandle(axesHandle); fprintf('窗口已关闭。\n'); return; end
    show(robot, q_trajectory(:,k), 'PreservePlot', false, 'Parent', axesHandle, 'Frames', 'off');
    title(axesHandle, sprintf('轨迹动画 (时间: %.2f s)', timePoints(k)));
    drawnow limitrate;
end
fprintf('仿真结束。\n');

%% --- 辅助函数 ---
function T = ctraj(T0, T1, N)
    if N == 0; T = []; return; end; if N == 1; T = T0; return; end
    R0 = T0(1:3,1:3); p0 = T0(1:3,4)'; R1 = T1(1:3,1:3); p1 = T1(1:3,4)';
    q0 = rotm2quat(R0); q1 = rotm2quat(R1);
    q_interval = (0:N-1)'/(N-1);
    q_interp = my_slerp(q0, q1, q_interval);
    R_interp = quat2rotm(q_interp);
    p_interp = zeros(N, 3);
    for j=1:3; p_interp(:,j) = linspace(p0(j), p1(j), N); end
    T = zeros(4,4,N);
    for k=1:N; T(:,:,k) = [R_interp(:,:,k), p_interp(k,:)'; 0 0 0 1]; end
end
function plot_stl(stl_path, ax, pose, color, scale_factor)
    try; [faces, vertices, ~] = stlread_community(stl_path); catch ME; warning('无法读取STL文件: %s。\n错误信息: %s', stl_path, ME.message); return; end
    scaled_vertices = (vertices * scale_factor) - mean(vertices * scale_factor, 1);
    R = pose(1:3, 1:3); T = pose(1:3, 4);
    transformed_vertices = (R * scaled_vertices' + T)';
    patch(ax, 'Faces', faces, 'Vertices', transformed_vertices, 'FaceColor', color, 'EdgeColor', 'none', 'FaceLighting', 'gouraud', 'AmbientStrength', 0.5);
end
function q_out = my_slerp(q0, q1, t)
    dot_product = dot(q0, q1);
    if dot_product < 0; q1 = -q1; dot_product = -dot_product; end
    if dot_product > 0.9995; q_out = (1-t)*q0 + t*q1; q_out = q_out ./ vecnorm(q_out, 2, 2); return; end
    omega = acos(dot_product); sin_omega = sin(omega);
    scale0 = sin((1-t)*omega) / sin_omega; scale1 = sin(t*omega) / sin_omega;
    q_out = scale0 .* q0 + scale1 .* q1;
end
function T_arc = generate_arc_trajectory(T_start, T_end, N, arc_factor)
    p_start_world = T_start(1:3, 4); p_end_world = T_end(1:3, 4);
    R_start = T_start(1:3, 1:3); R_end = T_end(1:3, 1:3);
    q_start = rotm2quat(R_start); q_end = rotm2quat(R_end);
    q_interval = (0:N-1)'/(N-1);
    q_interp = my_slerp(q_start, q_end, q_interval);
    R_interp = quat2rotm(q_interp);
    p_interp = zeros(N, 3);
    p_mid_linear = (p_start_world + p_end_world) / 2;
    p_mid_offset = [0; 0; -norm(p_end_world - p_start_world) * arc_factor];
    p_mid_arc = p_mid_linear + p_mid_offset;
    t = linspace(0, 1, N);
    for i = 1:N
        p_interp(i, :) = (1-t(i))^2 * p_start_world' + 2*(1-t(i))*t(i) * p_mid_arc' + t(i)^2 * p_end_world';
    end
    T_arc = zeros(4, 4, N);
    for k = 1:N; T_arc(:,:,k) = [R_interp(:,:,k), p_interp(k,:)'; 0 0 0 1]; end
end