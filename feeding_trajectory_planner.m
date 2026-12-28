%% myCobot 280 Pi 仿真脚本 (最终版 - 混合路径规划, 含冗余解连续性 + 碰撞检测 + 自动避障重规划)
%==========================================================================
% 新增:
%  - 自动避障重规划: 若引导点求解失败或候选均碰撞, 尝试一系列偏移位姿(向上抬升->左右前后偏移)
%  - 使用 trySolveWithAvoidance 封装重试逻辑
%==========================================================================
clear; clc; close all;

%% --- 步骤 0: 用户配置区域 ---
urdf_path = '/home/ps/PycharmProjects/mycobot_ros2/mycobot_description/urdf/mycobot_280_pi/mycobot_280_pi_matlab.urdf';
spoon_stl_path = '/home/ps/下载/Spoon.STL';
bowl_stl_path = '/home/ps/下载/Popcorn_bowl_v1.stl';
face_stl_path = '/home/ps/下载/ImageToStl.com_uploads_files_2958480_female+head/uploads_files_2958480_female+head.stl';
model_scale_factor = 0.001;

%% --- 步骤 1: 加载机器人与安装勺子 ---
robot = importrobot(urdf_path, 'DataFormat', 'column');
robot.Gravity = [0, 0, -9.81];
robot_ee_name = 'joint6_flange';

% 处理勺子 STL
[faces, vertices, ~] = stlread_community(spoon_stl_path);
scaled_vertices = vertices * model_scale_factor;
temp_spoon_stl_path = fullfile(tempdir, 'temp_spoon_visual.stl');
my_stlwrite(temp_spoon_stl_path, struct('faces', faces, 'vertices', scaled_vertices));

spoon = rigidBody('spoon'); j_spoon = rigidBodyJoint('j_spoon','fixed');
outward_offset = 0.05;
spoon_center = mean(scaled_vertices, 1);
spoon_rotation_matrix = eul2tform([0, pi/2, pi/2], 'ZYX');
R = spoon_rotation_matrix(1:3, 1:3); t_center = -R * spoon_center';
T_center_rotate = [R, t_center; 0 0 0 1];
T_offset = trvec2tform([0, 0, outward_offset]);
T_spoon = T_offset * T_center_rotate;
setFixedTransform(j_spoon, T_spoon); spoon.Joint = j_spoon;
addVisual(spoon, 'Mesh', temp_spoon_stl_path); addBody(robot, spoon, robot_ee_name);

% 勺头 TCP
bowl_tip_offset = min(scaled_vertices(:,1));
bowl_tip = rigidBody('bowl_tip');
j_bowltip = rigidBodyJoint('j_bowltip', 'fixed');
T_bowltip = trvec2tform([bowl_tip_offset, 0, 0]);
setFixedTransform(j_bowltip, T_bowltip); bowl_tip.Joint = j_bowltip;
addBody(robot, bowl_tip, 'spoon');
eeName = 'bowl_tip';

%% --- 步骤 2: 初始化场景与环境碰撞体 ---
figure('Name','myCobot 280 Pi - 混合路径规划','Units','normalized','OuterPosition',[0.1 0.1 0.8 0.8]);
axesHandle = gca;
show(robot, homeConfiguration(robot), 'Visuals', 'on','Parent',axesHandle,'Frames','off');
axis([-2 2 -2 2 -0.5 2]); axis equal; grid on; view(80,45); camlight headlight; material dull; hold on;

% 碗
[bowlF,bowlV] = stlread_community(bowl_stl_path);
bowlV = bowlV * model_scale_factor;
bowlCol = collisionMesh(bowlV);
bowl_position = [0.25, 0, 0.1];
bowlCol.Pose = trvec2tform(bowl_position - [0,0,0.05]);
show(bowlCol,'Parent',axesHandle);

% 人脸
[faceF,faceV] = stlread_community(face_stl_path);
faceV = faceV * model_scale_factor;
faceCol = collisionMesh(faceV);
mouth_position = [0.28, 0, 0.3];
faceCol.Pose = trvec2tform(mouth_position - [0.05,0,0.1]);
show(faceCol,'Parent',axesHandle);

plot3(mouth_position(1),mouth_position(2),mouth_position(3),'ro','MarkerFaceColor','r');

envObjects = {bowlCol, faceCol}; % 环境碰撞体集合

%% --- 步骤 3: 定义关键位姿 ---
homePose = getTransform(robot, homeConfiguration(robot), eeName);
scoop_orientation = eul2tform([0, 5*pi/6, 0]);
feed_orientation  = eul2tform([0, pi/2, 0]);
pose_above_bowl = trvec2tform(bowl_position + [0, 0, 0.1]) * scoop_orientation;
pose_in_bowl = trvec2tform(bowl_position) * scoop_orientation;
pose_transition = trvec2tform([0.2, 0, 0.35]) * feed_orientation;
pose_mouth_ready = trvec2tform(mouth_position + [-0.08, 0, 0]) * feed_orientation;
pose_at_mouth = trvec2tform(mouth_position) * feed_orientation;

%% --- 步骤 4: 路径规划 (含碰撞检测 + 自动避障重规划) ---
waypointPoses = {homePose, pose_above_bowl, pose_in_bowl, pose_above_bowl, ...
                 pose_transition, pose_mouth_ready, pose_at_mouth, pose_mouth_ready, homePose};
segmentDurations = [2, 1, 1, 1.5, 1.5, 1, 1, 2];
fps = 30;

% 插值理想轨迹
T_ideal = [];
for i = 1:numel(waypointPoses)-1
    T_segment = ctraj(waypointPoses{i}, waypointPoses{i+1}, round(segmentDurations(i)*fps));
    if i < numel(waypointPoses)-1
        T_ideal = cat(3, T_ideal, T_segment(:,:,1:end-1));
    else
        T_ideal = cat(3, T_ideal, T_segment);
    end
end

% GIK 设置
gik = generalizedInverseKinematics('RigidBodyTree',robot,'ConstraintInputs',{'pose','joint'});
poseConstraint = constraintPoseTarget(eeName); poseConstraint.OrientationTolerance=deg2rad(5); poseConstraint.PositionTolerance=0.005;
jointBounds = constraintJointBounds(robot);

% 采样引导点
sampling_step=10;
guide_indices=[1,sampling_step:sampling_step:size(T_ideal,3),size(T_ideal,3)];
guide_indices=unique(guide_indices);

nJ = numel(homeConfiguration(robot));
q_guides = zeros(nJ, numel(guide_indices));
currentConfig = homeConfiguration(robot);

% 自动避障参数
nTrials = 12;
perturbAmp = deg2rad(12);
maxUpSteps = 5;        % 向上尝试次数
upStepSize = 0.02;     % 每次抬升 2 cm
lateralOffsets = [0.03, -0.03, 0.02, -0.02]; % x/y 方向偏移（m）

fprintf('开始求解 %d 个引导点（含自动避障尝试）...\n', numel(guide_indices));

for ii = 1:numel(guide_indices)
    idx = guide_indices(ii);
    targetT = T_ideal(:,:,idx);
    
    % 尝试直接求解/碰撞过滤
    [cfg, info, usedT] = trySolveWithAvoidance(gik, poseConstraint, jointBounds, currentConfig, envObjects, nTrials, perturbAmp, maxUpSteps, upStepSize, lateralOffsets, targetT);
    
    if info.ExitFlag > 0
        q_guides(:,ii) = cfg;
        currentConfig = cfg;
        % 可视化一下已使用的（可能被偏移过的）目标位姿
        % showTransform(usedT);
    else
        warning('引导点 %d (轨迹索引 %d) 无可行非碰撞解，回退使用上一个解。', ii, idx);
        q_guides(:,ii) = currentConfig;
    end
end

% 插值生成密集轨迹
q_traj=[];
for i = 1:size(q_guides,2)-1
    duration = guide_times_safe(segmentDurations, i, numel(guide_indices)); % helper to avoid index issues
    numSteps=round(duration*fps);
    if numSteps <= 0, numSteps = 1; end
    [q_seg,~,~]=trapveltraj([q_guides(:,i),q_guides(:,i+1)],numSteps);
    if i < size(q_guides,2)-1
        q_traj=[q_traj, q_seg(:,1:end-1)];
    else
        q_traj=[q_traj, q_seg];
    end
end

%% --- 步骤 5: 动画演示 ---
for k=1:size(q_traj,2)
    show(robot,q_traj(:,k),'PreservePlot',false,'Parent',axesHandle,'Frames','off');
    show(bowlCol); show(faceCol);
    title(axesHandle,sprintf('混合路径规划+碰撞检测+避障 (step %d/%d)',k,size(q_traj,2)));
    drawnow limitrate;
end
disp('✅ 仿真完成：含自动避障重规划');

%% ----------------- 辅助函数区域 -----------------

function dur = guide_times_safe(segmentDurations, idx, nGuides)
    % 把 segmentDurations 映射到引导点间的时间（保守近似）
    totalT = sum(segmentDurations);
    dur = totalT / (nGuides-1);
    if isempty(dur) || ~isfinite(dur), dur = 0.1; end
end

function [bestCfg, solInfo, usedTransform] = trySolveWithAvoidance(gik, poseConstraint, jointBounds, lastConfig, envObjects, nTrials, perturbAmp, maxUpSteps, upStepSize, lateralOffsets, originalT)
    % 1) 先尝试直接求解
    poseConstraint.TargetTransform = originalT;
    [cfg, info] = solveGIKWithSeeds(gik, poseConstraint, jointBounds, lastConfig, nTrials, perturbAmp, envObjects);
    if info.ExitFlag > 0
        bestCfg = cfg; solInfo = info; usedTransform = originalT; return;
    end
    
    % 2) 依次尝试向上抬升若干步 (小幅抬升)
    for up = 1:maxUpSteps
        offsetT = trvec2tform([0, 0, up*upStepSize]);
        poseConstraint.TargetTransform = offsetT * originalT;
        [cfg, info] = solveGIKWithSeeds(gik, poseConstraint, jointBounds, lastConfig, nTrials, perturbAmp, envObjects);
        if info.ExitFlag > 0
            bestCfg = cfg; solInfo = info; usedTransform = poseConstraint.TargetTransform; return;
        end
    end
    
    % 3) 若向上不可行, 尝试左右/前后小幅位移 (结合抬升 + 侧移)
    for up = 0:maxUpSteps
        zOff = up * upStepSize;
        for j = 1:size(lateralOffsets,2)
            lat = lateralOffsets(j);
            % try +x lateral
            offsetT = trvec2tform([lat, 0, zOff]) * originalT;
            poseConstraint.TargetTransform = offsetT;
            [cfg, info] = solveGIKWithSeeds(gik, poseConstraint, jointBounds, lastConfig, nTrials, perturbAmp, envObjects);
            if info.ExitFlag > 0
                bestCfg = cfg; solInfo = info; usedTransform = poseConstraint.TargetTransform; return;
            end
            % try +y lateral
            offsetT = trvec2tform([0, lat, zOff]) * originalT;
            poseConstraint.TargetTransform = offsetT;
            [cfg, info] = solveGIKWithSeeds(gik, poseConstraint, jointBounds, lastConfig, nTrials, perturbAmp, envObjects);
            if info.ExitFlag > 0
                bestCfg = cfg; solInfo = info; usedTransform = poseConstraint.TargetTransform; return;
            end
        end
    end
    
    % 4) 全部尝试失败 -> 返回失败标志
    bestCfg = lastConfig;
    solInfo.ExitFlag = -1;
    usedTransform = originalT;
end

function [bestConfig, solInfo] = solveGIKWithSeeds(gik, poseConstraint, jointBounds, lastConfig, nTrials, perturbAmp, envObjects)
    % 多初值 GIK 求解 + 碰撞过滤 (envObjects: cell of collision objects)
    if isrow(lastConfig); lastConfig = lastConfig'; end
    nJ = numel(lastConfig);
    candidates = [];
    infos = [];
    % 尝试若干初值
    for t = 1:nTrials
        if t == 1
            seed = lastConfig;
        else
            seed = lastConfig + (rand(nJ,1)-0.5)*2*perturbAmp;
        end
        try
            [cfg, info] = gik(seed, poseConstraint, jointBounds);
            if info.ExitFlag > 0
                % 检查与环境碰撞（忽略自身碰撞）
                inCollision = false;
                for eo = 1:numel(envObjects)
                    if checkCollision(gik.RigidBodyTree, cfg, envObjects{eo}, 'IgnoreSelfCollision', 'on')
                        inCollision = true; break;
                    end
                end
                if ~inCollision
                    % 新解去重
                    isNew = true;
                    for c = 1:size(candidates,2)
                        if norm(candidates(:,c) - cfg) < 1e-4
                            isNew = false; break;
                        end
                    end
                    if isNew
                        candidates = [candidates, cfg];
                        infos = [infos, info];
                    end
                end
            end
        catch
            % 忽略异常
        end
    end
    if isempty(candidates)
        bestConfig = lastConfig;
        solInfo.ExitFlag = -1;
        return;
    end
    diffs = vecnorm(candidates - lastConfig, 2, 1);
    [~, idxMin] = min(diffs);
    bestConfig = candidates(:, idxMin);
    solInfo = infos(idxMin);
end

function T = ctraj(T0, T1, N)
    if N <= 1, T = repmat(T0,1,1,N); return; end
    R0 = T0(1:3,1:3); p0 = T0(1:3,4)';
    R1 = T1(1:3,1:3); p1 = T1(1:3,4)';
    q0 = rotm2quat(R0); q1 = rotm2quat(R1);
    qs = my_slerp(q0,q1,linspace(0,1,N)');
    pInterp = zeros(N,3);
    for j=1:3, pInterp(:,j)=linspace(p0(j),p1(j),N); end
    T = zeros(4,4,N);
    for k=1:N, T(:,:,k)=[quat2rotm(qs(k,:)), pInterp(k,:)'; 0 0 0 1]; end
end

function qs = my_slerp(q0, q1, t)
    if dot(q0,q1) < 0, q1 = -q1; end
    omega = acos(dot(q0,q1));
    if abs(omega) < 1e-6
        qs = repmat(q0, numel(t), 1);
        return;
    end
    qs = zeros(numel(t), 4);
    for i = 1:numel(t)
        s0 = sin((1-t(i))*omega)/sin(omega);
        s1 = sin(t(i)*omega)/sin(omega);
        qs(i,:) = s0*q0 + s1*q1;
    end
end
