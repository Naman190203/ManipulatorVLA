%% Stage 1: 5-DOF Symbolic FK, Geometric Jacobian & 6-DOF Pose Setup (x, y, z, alpha, beta, gamma)
clear; clc; close all;

%% 1. Link Parameters & Symbolic Definitions
syms D1 L2 L3 L4 D4 D5 real
syms q1 q2 q3 q4 q5 real

q_sym = [q1, q2, q3, q4, q5];
params_sym = [D1, L2, L3, L4, D4, D5];

% Numeric hardware dimensions (in meters)
D1_num = 0.043;
L2_num = 0.060;
L3_num = 0.0775;
L4_num = 0.080;
D4_num = 0.040;
D5_num = 0.080;

params_num = [D1_num, L2_num, L3_num, L4_num, D4_num, D5_num];

%% 2. Symbolic Forward Kinematics (T05) & Geometric Jacobian (JG)
T05_sym = fk_T05(q_sym, D1, L2, L3, L4, D4, D5);
P0_sym  = T05_sym(1:3, 4);
R0_sym  = T05_sym(1:3, 1:3);

JG_sym  = compute_jacobian(q_sym, D1, L2, L3, L4, D4, D5);

% Substitute numeric link dimensions now so only q1..q5 remain symbolic (speeds up evaluation)
T05_q = simplify(subs(T05_sym, params_sym, params_num));
JG_q  = simplify(subs(JG_sym,  params_sym, params_num));

% Optional: Convert symbolic expressions to fast numeric MATLAB function handles
% Use fk_fast(q1,q2,q3,q4,q5) and J_fast(q1,q2,q3,q4,q5) inside your loop!
fk_fast = matlabFunction(T05_q, 'Vars', {q1, q2, q3, q4, q5});
J_fast  = matlabFunction(JG_q,  'Vars', {q1, q2, q3, q4, q5});

fprintf('Symbolic FK, Geometric Jacobian, and fast numeric handles generated.\n');

%% 3. Initial & Final Poses: [x; y; z; alpha; beta; gamma]
% Define initial and final joint configurations (in degrees)
q0_deg = [20, 15, 30, 35, 15];
qf_deg = [40, 30, 15, 20, 30];

q0 = deg2rad(q0_deg);
qf = deg2rad(qf_deg);

% Evaluate 4x4 homogeneous transforms at q0 and qf
T_in  = fk_fast(q0(1), q0(2), q0(3), q0(4), q0(5));
T_fin = fk_fast(qf(1), qf(2), qf(3), qf(4), qf(5));

% Extract Initial Pose: [x; y; z; alpha; beta; gamma] (ZYX Euler angles in rad)
P_in   = T_in(1:3, 4);
eul_in = rotm_to_zyx(T_in(1:3, 1:3));   % [alpha; beta; gamma]
X_in   = [P_in; eul_in];                % 6x1 initial pose vector

% Extract Final Pose: [x; y; z; alpha; beta; gamma] (ZYX Euler angles in rad)
P_fin   = T_fin(1:3, 4);
eul_fin = rotm_to_zyx(T_fin(1:3, 1:3)); % [alpha; beta; gamma]
X_fin   = [P_fin; eul_fin];             % 6x1 final pose vector

fprintf('\n--- Initial Pose X_in ---\n');
fprintf('Position (m):         x = %.6f, y = %.6f, z = %.6f\n', X_in(1:3));
fprintf('Orientation (rad):    alpha = %.6f, beta = %.6f, gamma = %.6f\n', X_in(4:6));
fprintf('Orientation (deg):    alpha = %.2f, beta = %.2f, gamma = %.2f\n', rad2deg(X_in(4:6)));

fprintf('\n--- Final Pose X_fin ---\n');
fprintf('Position (m):         x = %.6f, y = %.6f, z = %.6f\n', X_fin(1:3));
fprintf('Orientation (rad):    alpha = %.6f, beta = %.6f, gamma = %.6f\n', X_fin(4:6));
fprintf('Orientation (deg):    alpha = %.2f, beta = %.2f, gamma = %.2f\n', rad2deg(X_fin(4:6)));

%% 4. Evaluate & Print Geometric Jacobian (With Hard-Coded Theta Option)
use_hardcoded_theta = false;           % Set true to test custom angles, false to use q0
theta_jac_deg = [20, 15, 30, 35, 15];

if use_hardcoded_theta
    q_eval = deg2rad(theta_jac_deg);
else
    q_eval = q0;
end

JG_num = J_fast(q_eval(1), q_eval(2), q_eval(3), q_eval(4), q_eval(5));

fprintf('\nEvaluated 6x5 Geometric Jacobian JG at theta (deg) = [%.2f, %.2f, %.2f, %.2f, %.2f]:\n', rad2deg(q_eval));
disp(JG_num);

%% 5. 6-DOF Trajectory Generation (Position + Euler Angles)
dt = 0.001;
T  = 0:dt:10;
N  = length(T);

% 6 x N Desired Pose Matrix: rows 1:3 = [x; y; z], rows 4:6 = [alpha; beta; gamma]
A = [linspace(X_in(1), X_fin(1), N);
     linspace(X_in(2), X_fin(2), N);
     linspace(X_in(3), X_fin(3), N);
     linspace(X_in(4), X_fin(4), N);
     linspace(X_in(5), X_fin(5), N);
     linspace(X_in(6), X_fin(6), N)];

% 6 x N Feedforward Desired Velocity Matrix (X_dot_d)
A_dot = [zeros(6, 1), diff(A, 1, 2) / dt];

fprintf('6-DOF Trajectory Matrix A (%dx%d) and Velocity Matrix A_dot (%dx%d) ready.\n', size(A), size(A_dot));


%% ========================== HELPER FUNCTIONS ============================

function eul = rotm_to_zyx(R)
%ROTM_TO_ZYX Extract ZYX Euler angles [alpha; beta; gamma] (in rad) from 3x3 rotation matrix R
%   R = Rz(alpha) * Ry(beta) * Rx(gamma)
    sy = sqrt(R(1,1)^2 + R(2,1)^2);
    singular = sy < 1e-6;
    if ~singular
        alpha = atan2(R(2,1), R(1,1));
        beta  = atan2(-R(3,1), sy);
        gamma = atan2(R(3,2), R(3,3));
    else
        alpha = atan2(-R(1,2), R(2,2));
        beta  = atan2(-R(3,1), sy);
        gamma = 0;
    end
    eul = [alpha; beta; gamma];
end

function JA = geometric_to_analytical_jacobian(JG, eul)
%GEOMETRIC_TO_ANALYTICAL_JACOBIAN Converts 6x5 Geometric Jacobian JG to Analytical Jacobian JA
%   Maps q_dot -> [x_dot; y_dot; z_dot; alpha_dot; beta_dot; gamma_dot]
    alpha = eul(1);
    beta  = eul(2);
    
    % Transformation matrix T_omega where omega = T_omega * [alpha_dot; beta_dot; gamma_dot]
    T_omega = [0, -sin(alpha), cos(alpha)*cos(beta);
               0,  cos(alpha), sin(alpha)*cos(beta);
               1,  0,         -sin(beta)];
           
    % Build 6x6 block diagonal transformation
    T_A = blkdiag(eye(3), T_omega);
    JA  = T_A \ JG;  % Equivalent to inv(T_A) * JG
end


%% Closed-Loop Control Simulation Setup
K_gain = 20.0;         % Proportional control gain
q_actual_deg = [10, 5, 45, 20, 30];
q_current = deg2rad(q_actual_deg(:));     % Initialize working joint angles vector (5x1)

% Preallocate history logging arrays for plotting later
q_history   = zeros(5, N);
X_history   = zeros(6, N);
error_hist  = zeros(6, N);

fprintf('Starting closed-loop trajectory tracking simulation...\n');


for k = 1:N
    % 1. Extract the desired pose and velocity for time step k
    X_d     = A(:, k);
    X_dot_d = A_dot(:, k);

    % 2. Compute current Forward Kinematics (Position + Euler Angles)
    T_curr   = fk_fast(q_current(1), q_current(2), q_current(3), q_current(4), q_current(5));
    P_curr   = T_curr(1:3, 4);
    eul_curr = rotm_to_zyx(T_curr(1:3, 1:3));
    X_curr   = [P_curr; eul_curr];


    % 3. Compute 6x1 Error Vector (Position Error + Wrapped Euler Angle Error)
    e_pos = X_d(1:3) - X_curr(1:3);
    e_ori = wrapToPi(X_d(4:6) - X_curr(4:6)); 
    e     = [e_pos; e_ori];


    % 4. Evaluate Geometric Jacobian and convert to Analytical Jacobian (JA)
    JG_num = J_fast(q_current(1), q_current(2), q_current(3), q_current(4), q_current(5));
    JA     = geometric_to_analytical_jacobian(JG_num, eul_curr);

    % 5. Resolved-Rate Control Law: q_dot = pinv(JA) * (X_dot_d + K * e)
    q_dot  = pinv(JA) * (X_dot_d + K_gain * e);

    % 6. Euler Integration to update joint angles
    q_current = q_current + dt * q_dot;

    % Log history for plotting later
    q_history(:, k)  = q_current;
    X_history(:, k)  = X_curr;
    error_hist(:, k) = e;
end % Closes the for k = 1:N loop

fprintf('Simulation completed successfully!\n');

%% 6. Enhanced Plotting Results (Professional Styling with Dark Grids)
figure('Name', '5-DOF Manipulator Performance', 'Color', [1 1 1], 'Position', [150, 150, 850, 900]);

% --- Subplot 1: 3D Spatial Trajectory ---
subplot(2,1,1);
plot3(A(1,:), A(2,:), A(3,:), '--', 'Color', [0.85 0.32 0.10], 'LineWidth', 2.2); hold on; % Desired path (Orange-Red dashed)
plot3(X_history(1,:), X_history(2,:), X_history(3,:), '-', 'Color', [0.10 0.45 0.70], 'LineWidth', 2.0);  % Actual path (Deep Blue solid)

% Add start and end point markers for immediate visual orientation
scatter3(A(1,1), A(2,1), A(3,1), 70, 'filled', 'MarkerFaceColor', [0.0 0.6 0.0]);       % Green = Start
scatter3(A(1,end), A(2,end), A(3,end), 70, 'filled', 'MarkerFaceColor', [0.8 0.0 0.0]); % Red = End

grid on; axis equal; box on;
view(135, 30); % Custom 3D perspective angle for better depth

% Darken the grid lines
set(gca, 'GridColor', [0.3 0.3 0.3], 'GridAlpha', 0.6, 'FontSize', 10, 'LineWidth', 1.1);

legend({'Desired Path (A_d)', 'Actual Path (X)', 'Start Point', 'End Point'}, ...
    'Location', 'best', 'FontSize', 10, 'Box', 'on');
title('3D End-Effector Spatial Trajectory', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('X (m)', 'FontSize', 11, 'FontWeight', 'bold'); 
ylabel('Y (m)', 'FontSize', 11, 'FontWeight', 'bold'); 
zlabel('Z (m)', 'FontSize', 11, 'FontWeight', 'bold');

% --- Subplot 2: Euclidean Position Tracking Error Magnitude ---
subplot(2,1,2);
pos_error_norm = sqrt(sum(error_hist(1:3,:).^2, 1)); % Euclidean distance error

plot(T, pos_error_norm, '-', 'Color', [0.15 0.65 0.15], 'LineWidth', 1.8); hold on;

grid on; box on;

% Darken the grid lines here as well
set(gca, 'GridColor', [0.3 0.3 0.3], 'GridAlpha', 0.6, 'FontSize', 10, 'LineWidth', 1.1);

legend('Position Error Magnitude', 'Location', 'best', 'FontSize', 10, 'Box', 'on');
title('Total Cartesian Position Error', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Time (s)', 'FontSize', 11, 'FontWeight', 'bold'); 
ylabel('Error (m)', 'FontSize', 11, 'FontWeight', 'bold');

% Overall figure title
sgtitle('Closed-Loop Trajectory Tracking Performance', 'FontSize', 14, 'FontWeight', 'bold');
% % Plot 2: Orientation Tracking (Euler Angles \alpha, \beta, \gamma)
% subplot(2,2,2);
% plot(T, rad2deg(A(4,:)), 'r--', T, rad2deg(A(5,:)), 'g--', T, rad2deg(A(6,:)), 'b--', ...
%     T, rad2deg(X_history(4,:)), 'r-', T, rad2deg(X_history(5,:)), 'g-', T, rad2deg(X_history(6,:)), 'b-', 'LineWidth', 1.5);
% legend('\alpha_d', '\beta_d', '\gamma_d', '\alpha', '\beta', '\gamma', 'Location', 'best');
% title('Orientation Tracking');
% xlabel('Time (s)'); ylabel('Angles (deg)'); grid on;
% 
% % Plot 3: Cartesian Position Errors (Individual X, Y, Z components)
% subplot(2,2,3);
% plot(T, error_hist(1,:), 'r-', T, error_hist(2,:), 'g-', T, error_hist(3,:), 'b-', 'LineWidth', 1.5);
% legend('Error X', 'Error Y', 'Error Z', 'Location', 'best');
% title('Cartesian Position Errors');
% xlabel('Time (s)'); ylabel('Error (m)'); grid on;
% 
% % Plot 4: Joint Angle Trajectories (q1 to q5)
% subplot(2,2,4);
% plot(T, rad2deg(q_history)', 'LineWidth', 1.2);
% legend('q1', 'q2', 'q3', 'q4', 'q5', 'Location', 'best');
% title('Joint Angle Trajectories');
% xlabel('Time (s)'); ylabel('Joint Angles (deg)'); grid on;


function T = T01(t1, D1)
    c = cos(t1); s = sin(t1);
    T = [s,  0, -c,  0;
        -c,  0, -s,  0;
         0,  1,  0,  D1;
         0,  0,  0,  1];
end

function T = T12(t2, L2)
    c = cos(t2); s = sin(t2);
    T = [c, -s, 0, L2*c;
         s,  c, 0, L2*s;
         0,  0, 1,    0;
         0,  0, 0,    1];
end

function T = T23(t3, L3)
    c = cos(t3); s = sin(t3);
    T = [c, -s, 0, L3*c;
         s,  c, 0, L3*s;
         0,  0, 1,    0;
         0,  0, 0,    1];
end

function T = T34(t4, L4, D4)
    c4 = cos(t4); s4 = sin(t4);
    T = [c4, 0,  s4, c4*L4 + D4*s4;
         s4, 0, -c4, L4*s4 - c4*D4;
         0,  1,   0,             0;
         0,  0,   0,             1];
end

function T = T45(t5, D5)
    c = cos(t5); s = sin(t5);
    T = [c, -s, 0, 0;
         s,  c, 0, 0;
         0,  0, 1, D5;
         0,  0, 0, 1];
end

function T05 = fk_T05(q, D1, L2, L3, L4, D4, D5)
    t1 = q(1); t2 = q(2); t3 = q(3); t4 = q(4); t5 = q(5);
    T05 = T01(t1, D1) * T12(t2, L2) * T23(t3, L3) * T34(t4, L4, D4) * T45(t5, D5);
end

function JG = compute_jacobian(q, D1, L2, L3, L4, D4, D5)
    t1 = q(1); t2 = q(2); t3 = q(3); t4 = q(4); t5 = q(5);

    T01_ = T01(t1, D1);
    T02_ = T01_ * T12(t2, L2);
    T03_ = T02_ * T23(t3, L3);
    T04_ = T03_ * T34(t4, L4, D4);
    T05_ = T04_ * T45(t5, D5);

    p0 = [0; 0; 0];
    p1 = T01_(1:3, 4);
    p2 = T02_(1:3, 4);
    p3 = T03_(1:3, 4);
    p4 = T04_(1:3, 4);
    p5 = T05_(1:3, 4);

    z0 = [0; 0; 1];
    z1 = T01_(1:3, 3);
    z2 = T02_(1:3, 3);
    z3 = T03_(1:3, 3);
    z4 = T04_(1:3, 3);

    JP1 = cross(z0, p5 - p0);
    JP2 = cross(z1, p5 - p1);
    JP3 = cross(z2, p5 - p2);
    JP4 = cross(z3, p5 - p3);
    JP5 = cross(z4, p5 - p4);

    JP = [JP1, JP2, JP3, JP4, JP5];
    JO = [z0, z1, z2, z3, z4];

    JG = [JP; JO];
end